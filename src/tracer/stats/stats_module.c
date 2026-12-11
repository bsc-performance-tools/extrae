/*****************************************************************************\
 *                        ANALYSIS PERFORMANCE TOOLS                         *
 *                                   Extrae                                  *
 *              Instrumentation package for parallel applications            *
 *****************************************************************************
 *     ___     This library is free software; you can redistribute it and/or *
 *    /  __         modify it under the terms of the GNU LGPL as published   *
 *   /  /  _____    by the Free Software Foundation; either version 2.1      *
 *  /  /  /     \   of the License, or (at your option) any later version.   *
 * (  (  ( B S C )                                                           *
 *  \  \  \_____/   This library is distributed in hope that it will be      *
 *   \  \__         useful but WITHOUT ANY WARRANTY; without even the        *
 *    \___          implied warranty of MERCHANTABILITY or FITNESS FOR A     *
 *                  PARTICULAR PURPOSE. See the GNU LGPL for more details.   *
 *                                                                           *
 * You should have received a copy of the GNU Lesser General Public License  *
 * along with this library; if not, write to the Free Software Foundation,   *
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA          *
 * The GNU LEsser General Public License is contained in the file COPYING.   *
 *                                 ---------                                 *
 *   Barcelona Supercomputing Center - Centro Nacional de Supercomputacion   *
\*****************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <strings.h>
#include "stats_module.h"

#include "common.h"
#include "change_mode.h"
#include "omp_stats.h"
#include "taskid.h"
#include "threadid.h"
#include "wrapper.h"
#include "xalloc.h"

/**
 * This files manages the runtime statistics reported in burst mode.
 * To add a new runtime statistic provide the functions listed in "stats_vtable_st (stats_module.h)",
 *   define a new group in 'enum stats_group'(stats_types.h) and add another entry in "stats_vtable_st virtual_table" below.
 * 
 * Every statistics object is an 'xtr_stats_t', which holds one slot per runtime.
 * A slot is NULL when that runtime's statistics are disabled. Objects are used in two ways:
 *  - The accumulator of a thread: stored in the 'stats' field of its thread data and created
 *    on first use (see 'xtr_stats_get_thread_accumulator'). The update routines called from
 *    the wrappers add the thread's runtime activity to it. Only the owner thread touches it.
 *  - Snapshots and deltas: copies of an accumulator taken at a given time
 *    ('xtr_stats_dup_current_stats', 'xtr_stats_copy_current_stats') and differences between
 *    them ('xtr_stats_subtract'). These are what other modules, like burst mode, keep and report.
 * 
 * To add statistics for a new runtime, its only needed to implement the operations on 
 * the single objects listed in the vtable.
 * this module finds the calling thread's accumulator for them.
 * 
 * The descriptions of the statistics of each runtime are stored in 'runtime_descriptions',
 * this is a type and a label for each statistic.
*/

/**
 * Descriptions of the statistics of each enabled runtime, indexed by 'enum stats_group'.
*/
static stats_info_t *runtime_descriptions[NUM_STATS_GROUPS] = {0};

/**
 * TRUE for the runtimes whose statistics have been initialized.
 */
static int stats_group_enabled[NUM_STATS_GROUPS] = {0};

static int stats_initialized = FALSE;

/*
  virtual table to achieve polymorphisim
*/
static stats_vtable_st virtual_table [NUM_STATS_GROUPS] =
{
#if defined(NEW_OMP_SUPPORT)
	[OMP_STATS_GROUP] =
	{
		.new = xtr_stats_OMP_new,
		.reset = xtr_stats_OMP_reset,
		.copyto = xtr_stats_OMP_copy,
		.subtract = xtr_stats_OMP_subtract,
		.get_positive_values_and_ids = xtr_stats_OMP_get_positive_values,
		.get_ids_and_descriptions = xtr_stats_OMP_get_types_and_descriptions,
		.free = xtr_stats_OMP_free,
		.nevents = OMP_BURST_STATS_COUNT,
	},
#endif
#if defined(MPI_SUPPORT)
	[MPI_STATS_GROUP] =
	{
		.new = xtr_stats_MPI_new,
		.reset = xtr_stats_MPI_reset,
		.copyto = xtr_stats_MPI_copy,
		.subtract = xtr_stats_MPI_subtract,
		.get_positive_values_and_ids = xtr_stats_MPI_get_positive_values,
		.get_ids_and_descriptions = xtr_stats_MPI_get_types_and_descriptions,
		.free = xtr_stats_MPI_free,
		.nevents = MPI_BURST_STATS_COUNT,
	}
#endif
};

/**
 * @brief Initializes runtime statistics for OpenMP and MPI if they are enabled and not already initialized.
 * 
 * This function checks if tracing of OpenMP and MPI statistics is enabled. If so, and if the respective
 * runtime statistics are not already initialized, it initializes them. Each thread creates its own
 * accumulator the first time it uses it (see xtr_stats_get_thread_accumulator).
 */
void xtr_stats_initialize (void)
{
#if defined(NEW_OMP_SUPPORT)
	if (TRACING_OMP_STATISTICS && !stats_group_enabled[OMP_STATS_GROUP])
	{
		runtime_descriptions[OMP_STATS_GROUP] = virtual_table[OMP_STATS_GROUP].get_ids_and_descriptions();
		stats_group_enabled[OMP_STATS_GROUP] = TRUE;
	}
#endif
#if defined(MPI_SUPPORT)
	if (TRACING_MPI_STATISTICS && !stats_group_enabled[MPI_STATS_GROUP])
	{
		xtr_stats_MPI_init();
		runtime_descriptions[MPI_STATS_GROUP] = virtual_table[MPI_STATS_GROUP].get_ids_and_descriptions();
		stats_group_enabled[MPI_STATS_GROUP] = TRUE;
	}
#endif
	__atomic_store_n(&stats_initialized, TRUE, __ATOMIC_RELEASE);
}

/**
 * @brief Creates a statistics object with one zeroed slot per enabled runtime.
 *
 * Used both for the accumulator of a thread and for snapshots.
 */
static xtr_stats_t *xtr_stats_new_empty (void)
{
	xtr_stats_t *stats_obj = xmalloc_and_zero(sizeof(xtr_stats_t));

	for (int i = 0; i < NUM_STATS_GROUPS; ++i)
	{
		if (stats_group_enabled[i])
		{
			stats_obj->slots[i] = virtual_table[i].new();
		}
	}
	return stats_obj;
}

/**
 * @brief Returns the accumulator of a thread, creating it on first use.
 *
 * The accumulator is the object that keeps count of the activity of the thread as it happens.
 * Not meant to be read for reporting: take a snapshot with xtr_stats_copy_current_stats instead.
 *
 * The accumulator is stored in the thread data of tid and owned by this module.
 * It is created by the thread that owns tid, the first time that thread needs it.
 *
 * @param tid Thread whose accumulator is requested. Must be the calling thread's id.
 * @return xtr_stats_t* The accumulator of tid, or NULL if the module is not initialized.
 *
 * @note Only the owner thread updates its accumulator. Other threads must not read it.
 *       snapshots are what can be shared.
 */
xtr_stats_t *xtr_stats_get_thread_accumulator (unsigned tid)
{
	Extrae_thread_trace_data_t *thread = NULL;

	if (!__atomic_load_n(&stats_initialized, __ATOMIC_ACQUIRE))
		return NULL;

	if ((thread = get_thread_trace_data(tid)) == NULL)
		return NULL;

	if (thread->stats == NULL)
	{
		thread->stats = xtr_stats_new_empty();
	}
	return thread->stats;
}

/**
 * @brief Resets a statistics object.
 * 
 * This function sets every statistics field to zero in the given object.
 *
 * @param stats_obj Pointer to the statistics object to be reset.
 */
void xtr_stats_reset (xtr_stats_t *stats_obj)
{
	for (int i=0; i<NUM_STATS_GROUPS; ++i)
	{
		if (stats_obj->slots[i] != NULL)
		{
			virtual_table[i].reset(stats_obj->slots[i]);
		}
	}
}

/**
 * @brief Creates a snapshot of the calling thread's accumulator.
 * 
 * Allocates one slot for every enabled runtime and copies into it the
 * current statistics of the calling thread.
 *
 * @return xtr_stats_t* A pointer to the newly created statistics object.
 *
 * @note The caller is responsible for freeing the returned object by calling xtr_stats_free
 */
xtr_stats_t *xtr_stats_dup_current_stats (void)
{
	xtr_stats_t *new_obj = xtr_stats_new_empty();

	xtr_stats_copy_current_stats(new_obj);
	return new_obj;
}

/**
 * @brief Copies statistics data from one statistics object to another.
 * 
 * The copy is performed only for the runtimes present in both objects.
 *
 * @param stats_obj_from Pointer to the source statistics object.
 * @param stats_obj_to Pointer to the destination statistics object.
 */
void xtr_stats_copyto (xtr_stats_t *stats_obj_from, xtr_stats_t *stats_obj_to)
{
	for (int i=0; i<NUM_STATS_GROUPS; ++i)
	{
		if (stats_obj_from->slots[i] != NULL && stats_obj_to->slots[i] != NULL)
		{
			virtual_table[i].copyto(stats_obj_from->slots[i], stats_obj_to->slots[i]);
		}
	}
}

/**
 * @brief Copies the calling thread's accumulator into a statistics object.
 * 
 * Creates the accumulator if this is the thread's first use. The destination
 * is zeroed if the module is not initialized.
 *
 * @param stats_obj_to Pointer to the destination statistics object.
 */
void xtr_stats_copy_current_stats (xtr_stats_t *stats_obj_to)
{
	xtr_stats_t *accumulator = xtr_stats_get_thread_accumulator(THREADID);

	if (accumulator != NULL)
	{
		xtr_stats_copyto(accumulator, stats_obj_to);
	}
	else
	{
		xtr_stats_reset(stats_obj_to);
	}
}

/**
 * @brief Retrieves positive values statistics and their types from a statistics object.
 * 
 * This function iterates through the runtimes of a statistics object, retrieves positive values and their
 * corresponding types, and stores them in the provided output arrays.
 *
 * @param stats_obj Pointer to the statistics object.
 * @param out_num Array where the number of positive values of each runtime will be stored.
 * @param out_ids Array where the types of positive values will be stored.
 * @param out_values Array where the positive values will be stored.
 * 
 * @note Reports only positive values to avoid constantly dumping events with value 0 in spawn threads where no MPI is executed
 */
void xtr_stats_get_values (xtr_stats_t *stats_obj, int out_num[], INT32 out_ids[][STATS_SIZE_PER_GROUP], UINT64 out_values[][STATS_SIZE_PER_GROUP])
{
	for (int i=0; i<NUM_STATS_GROUPS; ++i)
	{
		if (stats_obj->slots[i] != NULL)
		{
			out_num[i] = virtual_table[i].get_positive_values_and_ids(stats_obj->slots[i], out_ids[i], out_values[i]);
		}
	}
}

/**
 * @brief Sets which statistics of a runtime group are emitted into the trace.
 *
 * Every statistic is reported by default. 
 * This routine replaces them with the statistics whose name matches one of the entries in 'metrics_to_report'.
 * Empty entries are skipped and unknown names are reported with a warning.
 * The statistics are still collected; this only filters what is emitted.
 *
 * @param metrics_to_report Array of statistic names. Ignored when 'num_metrics' is ENABLE_ALL_METRICS.
 * @param num_metrics Number of entries in 'metrics_to_report', or ENABLE_ALL_METRICS to select all the statistics of the group.
 * @param group Runtime group the names refer to.
 *
 * @return The number of selected statistics, or -1 if 'group' is not available in this library.
 *
 * @note To be called while parsing the configuration, before tracing starts. Not thread safe.
 */
int xtr_stats_set_metrics_to_report(char **metrics_to_report, int num_metrics, enum stats_group group)
{
	static const char *group_names[NUM_STATS_GROUPS] =
	{
		[MPI_STATS_GROUP] = "MPI",
		[OMP_STATS_GROUP] = "OpenMP",
	};
	stats_info_t *stats_info = NULL;
	int num_selected = 0;
	int select_all = (num_metrics == ENABLE_ALL_METRICS);

	if (group <= WRONG_STATS_GROUP || group >= NUM_STATS_GROUPS || virtual_table[group].get_ids_and_descriptions == NULL)
	{
		return -1;
	}

	stats_info = virtual_table[group].get_ids_and_descriptions();

	for (int j = 0; stats_info[j].id != -1; ++j)
	{
		stats_info[j].report_enabled = select_all;
		if (select_all)
		{
			++num_selected;
		}
	}

	if (select_all)
	{
		return num_selected;
	}

	for (int i = 0; i < num_metrics; ++i)
	{
		int found = FALSE;

		if (metrics_to_report[i] == NULL || metrics_to_report[i][0] == '\0')
		{
			continue;
		}

		for (int j = 0; stats_info[j].id != -1; ++j)
		{
			if (strcasecmp(stats_info[j].name, metrics_to_report[i]) == 0)
			{
				if (!stats_info[j].report_enabled)
				{
					stats_info[j].report_enabled = TRUE;
					++num_selected;
				}
				found = TRUE;
				break;
			}
		}

		if (!found && TASKID == 0)
		{
			fprintf(stderr, PACKAGE_NAME": Warning! Unknown %s runtime statistic '%s'. It will be ignored.\n",
			    group_names[group], metrics_to_report[i]);
		}
	}

	return num_selected;
}

/**
 * @brief Retrieves the statistics ids and descriptions for all loaded statistics objects.
 * 
 * This function retrieves the IDs and descriptions for the enabled runtime statistics objects
 * Returning the addess of the array that holds them 'runtime_descriptions'
 * Each position on the array corresponds to a specific runtime object description
 * see (stats_types.h) ,'OMP_stats_info' and 'MPI_stats_info' in 'omp_stats.c' and 'mpi_stats.c'
 * both of them have a terminating element that has the values {-1, NULL}
 * The 'stats_info_t' struct that stores a pair of elements:
 * id and description.
 *
 * @return The Address of the description table of the runtime statistics
 */
stats_info_t **xtr_stats_get_description_table(void)
{
	return runtime_descriptions;
}

/**
 * @brief Subtracts one statistics object from another and stores the result in a destination object.
 * 
 * The subtraction is performed only for the runtimes present in all three objects.
 *
 * @param minuend Pointer to the minuend statistics object (from which values are subtracted).
 * @param subtrahend Pointer to the subtrahend statistics object (which is subtracted).
 * @param destination Pointer to the statistics object where the result is stored.
 *
 * @note destination may be the same object as minuend or subtrahend.
 */
void xtr_stats_subtract (xtr_stats_t *minuend, xtr_stats_t *subtrahend, xtr_stats_t *destination)
{
	for (int i = 0; i< NUM_STATS_GROUPS; ++i)
	{
		if (minuend->slots[i] != NULL && subtrahend->slots[i] != NULL && destination->slots[i] != NULL)
		{
			virtual_table[i].subtract(minuend->slots[i], subtrahend->slots[i], destination->slots[i]);
		}
	}
}

/**
 * @brief Frees a statistics object.
 * 
 * This function deallocates the slot of each runtime and the object itself.
 *
 * @param stats Pointer to the statistics object to be freed.
 * 
 * @note The caller must ensure that the statistics object is no longer needed before calling this function.
 */
void xtr_stats_free (xtr_stats_t *stats)
{
	if (stats == NULL)
		return;

	for (int i =0; i<NUM_STATS_GROUPS; ++i)
	{
		if (stats->slots[i] != NULL)
		{
			virtual_table[i].free(stats->slots[i]);
		}
	}
	xfree(stats);
}

/**
 * @brief Finalizes and releases resources allocated for runtime statistics module
 * 
 * This function deallocates the accumulator stored in the thread data of every thread.
 * It must run before the thread data is freed.
 *
 * @note The caller must ensure that no thread updates the runtime statistics after calling this function.
 */
void xtr_stats_finalize (void)
{
	unsigned max_threads = Backend_getMaximumOfThreads();

	__atomic_store_n(&stats_initialized, FALSE, __ATOMIC_RELEASE);

	for (unsigned tid = 0; tid < max_threads; ++tid)
	{
		Extrae_thread_trace_data_t *thread = get_thread_trace_data(tid);

		if (thread != NULL && thread->stats != NULL)
		{
			xtr_stats_free(thread->stats);
			thread->stats = NULL;
		}
	}

	for (int i = 0; i < NUM_STATS_GROUPS; ++i)
	{
		runtime_descriptions[i] = NULL;
		stats_group_enabled[i] = FALSE;
	}
}

/**
 * @brief Prints debug statistics of a statistics object.
 * 
 * This function prints the statistics of the enabled runtimes present in stats_obj.
 *
 * @param stats_obj Pointer to the statistics object to print.
 */
void xtr_print_debug_stats (xtr_stats_t *stats_obj)
{
#if defined(MPI_SUPPORT)
	if (TRACING_MPI_STATISTICS && stats_obj->slots[MPI_STATS_GROUP] != NULL)
	{
		xtr_print_debug_mpi_stats(stats_obj->slots[MPI_STATS_GROUP]);
	}
#endif
#if defined(NEW_OMP_SUPPORT)
	if (TRACING_OMP_STATISTICS && stats_obj->slots[OMP_STATS_GROUP] != NULL)
	{
		xtr_print_debug_omp_stats(stats_obj->slots[OMP_STATS_GROUP]);
	}
#endif
}
