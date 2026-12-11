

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
#include <string.h>
#include "omp_stats.h"
#include "stats_module.h"

#include "common.h"
#include "change_mode.h"
#include "omp_utils.h"
#include "taskid.h"
#include "threadid.h"
#include "xalloc.h"
#include "wrapper.h"

// #define DEBUG 

#if defined(DEBUG)
#define DEBUG_MSG(format, args...) \
	{ if(TASKID == 0 && THREADID == 0) fprintf (stderr, PACKAGE_NAME " [DEBUG] : " format " \n", ## args); }
#else
#define DEBUG_MSG(format, args...)
#endif

/**
 * Description table for OpenMP satistics, indexed by statistic id.
 * The address of this table will be returned when requesting 'xtr_stats_OMP_get_types_and_descriptions'
 * 'name' is the identifier accepted in <openmp><runtime-statistics> and
 * 'report_enabled' defaults to TRUE so that every statistic is emitted unless
 * the XML selects a subset (see 'xtr_stats_set_metrics_to_report').
 */
static stats_info_t OMP_stats_info[] = {
	[OMP_BURST_STATS_TIME_IN_RUNNING] = { OMP_BURST_STATS_TIME_IN_RUNNING, "TIME_IN_RUNNING", "Elapsed time in useful inside parallel regions", TRUE },
	[OMP_BURST_STATS_TIME_IN_SYNC] = { OMP_BURST_STATS_TIME_IN_SYNC, "TIME_IN_SYNC", "Elapsed time in OpenMP synchronization", TRUE },
	[OMP_BURST_STATS_TIME_IN_OVERHEAD] = { OMP_BURST_STATS_TIME_IN_OVERHEAD, "TIME_IN_OVERHEAD", "Elapsed time in OpenMP runtime overhead", TRUE },
	[OMP_BURST_STATS_RUNNING_COUNT] = { OMP_BURST_STATS_RUNNING_COUNT, "RUNNING_COUNT", "Number of useful bursts inside parallel regions", TRUE },
	[OMP_BURST_STATS_SYNC_COUNT] = { OMP_BURST_STATS_SYNC_COUNT, "SYNC_COUNT", "Number of OpenMP synchronization regions", TRUE },
	[OMP_BURST_STATS_OVERHEAD_COUNT] = { OMP_BURST_STATS_OVERHEAD_COUNT, "OVERHEAD_COUNT", "Number of OpenMP overhead regions", TRUE },
	[OMP_BURST_STATS_COUNT] = { -1, NULL, NULL, FALSE }
};

/**
 * @brief Returns the OpenMP statistics of the calling thread's accumulator, creating it on first use.
 *
 * Only the libraries built with burst mode contain the statistics module, so the
 * other libraries that compile this file never update OpenMP statistics.
 *
 * @return xtr_OpenMP_stats_t* The calling thread's OpenMP accumulator, or NULL if the statistics
 *         module is not initialized or OpenMP statistics are disabled.
 */
static xtr_OpenMP_stats_t *omp_stats_get_accumulator(void)
{
#if defined(HAVE_BURST)
  xtr_stats_t *accumulator = xtr_stats_get_thread_accumulator(THREADID);

  return accumulator != NULL ? (xtr_OpenMP_stats_t *)accumulator->slots[OMP_STATS_GROUP] : NULL;
#else
  return NULL;
#endif
}

/**
 * @brief Returns whether the statistic 'id' has been selected to be emitted.
 */
static inline int omp_stats_is_reported(int id)
{
	return OMP_stats_info[id].report_enabled;
}

/**
 * @brief Creates a new OpenMP statistics object.
 * 
 * This function allocates memory and initializes the OpenMP statistics of a single thread.
 * The region stack is not allocated here: the accumulator of a thread creates it on
 * its first region entry, and snapshots never use it.
 *
 * @return xtr_runtime_stats_t* Pointer to the newly created OpenMP statistics object.
 *
 * @note The caller must release the returned object with xtr_stats_OMP_free.
 */
xtr_runtime_stats_t *xtr_stats_OMP_new( void )
{
	xtr_OpenMP_stats_t * omp_stats = xmalloc_and_zero( sizeof(xtr_OpenMP_stats_t) );

  omp_stats->common_stats_fields.category = OMP_STATS_GROUP;
  omp_stats->common_stats_fields.data = xmalloc_and_zero(sizeof(stats_omp_thread_data_t));
  omp_stats->open_regions_stack = NULL;

  return (xtr_runtime_stats_t *)omp_stats;
}

/**
 * @brief Resets an OpenMP statistics object.
 * 
 * This function zeroes out all the statistics values of the object.
 *
 * @param stats Pointer to the OpenMP statistics object.
 */
void xtr_stats_OMP_reset( xtr_runtime_stats_t *stats )
{
  if(TRACING_OMP_STATISTICS)
  {
    stats_omp_thread_data_t *origin_data = stats->data;
    if(origin_data != NULL)
    {
      origin_data->elapsed_time[RUNNING] = 0;
      origin_data->elapsed_time[SYNCHRONIZATION] = 0;
      origin_data->elapsed_time[OVERHEAD] = 0;

      origin_data->begin_time[RUNNING] = 0;
      origin_data->begin_time[SYNCHRONIZATION] = 0;
      origin_data->begin_time[OVERHEAD] = 0;

      origin_data->count[RUNNING] = 0;
      origin_data->count[SYNCHRONIZATION] = 0;
      origin_data->count[OVERHEAD] = 0;
    }
  }
}

/**
 * @brief Copies OpenMP statistics from one object to another.
 *
 * @param stats_origin Pointer to the source OpenMP statistics object.
 * @param stats_destination Pointer to the destination OpenMP statistics object.
 */
void xtr_stats_OMP_copy( xtr_runtime_stats_t *stats_origin, xtr_runtime_stats_t *stats_destination )
{
  if( !TRACING_OMP_STATISTICS )
    return;

  stats_omp_thread_data_t *origin_data = stats_origin->data;
  stats_omp_thread_data_t *destination_data = stats_destination->data;

  if (origin_data != NULL && destination_data != NULL)
  {
    memcpy( destination_data, origin_data, sizeof(stats_omp_thread_data_t) );
  }
}

/**
 * @brief Subtracts OpenMP statistics of one object from another.
 *
 * @param minuend Pointer to the OpenMP statistics object from which to subtract statistics
 * @param subtrahend Pointer to the OpenMP statistics object to be subtracted.
 * @param destination Pointer to the destination OpenMP statistics object where the result will be stored.
 *
 * @note Every field is read before it is written, so destination may be minuend or subtrahend.
 */
void xtr_stats_OMP_subtract( xtr_runtime_stats_t *minuend, xtr_runtime_stats_t *subtrahend, xtr_runtime_stats_t *destination )
{
  if (TRACING_OMP_STATISTICS)
  {
    stats_omp_thread_data_t *minuend_data = minuend->data;
    stats_omp_thread_data_t *subtrahend_data = subtrahend->data;
    stats_omp_thread_data_t *destination_data = destination->data;

    if (minuend_data != NULL && subtrahend_data != NULL && destination_data != NULL)
    {
      for (unsigned int i=0; i< N_OMP_CATEGORIES; ++i)
      {
        destination_data->elapsed_time[i] = minuend_data->elapsed_time[i] - subtrahend_data->elapsed_time[i];
        destination_data->count[i] = minuend_data->count[i] - subtrahend_data->count[i];
      }
    }
  }
}

/**
 * @brief Retrieves OpenMP statistics values and types from a statistics object.
 * 
 * @param stats Pointer to the OpenMP statistics object.
 * @param out_statistic_type Pointer to the array to store statistic types.
 * @param out_values Pointer to the array to store statistic values.
 * @return unsigned int The number of events retrieved.
 * 
 * @note The caller must allocate sufficient memory for the output arrays.
 */
unsigned int xtr_stats_OMP_get_values( xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values )
{
  unsigned int nevents = 0;

  if (TRACING_OMP_STATISTICS)
  {
    stats_omp_thread_data_t *thread_data = stats->data;
    if (thread_data != NULL)
    {
      out_values[nevents] = thread_data->elapsed_time[RUNNING];
      out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_RUNNING;
      out_values[nevents] = thread_data->elapsed_time[SYNCHRONIZATION];
      out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_SYNC;
      out_values[nevents] = thread_data->elapsed_time[OVERHEAD];
      out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_OVERHEAD;
      out_values[nevents] = thread_data->count[RUNNING];
      out_statistic_type[nevents++] = OMP_BURST_STATS_RUNNING_COUNT;
      out_values[nevents] = thread_data->count[SYNCHRONIZATION];
      out_statistic_type[nevents++] = OMP_BURST_STATS_SYNC_COUNT;
      out_values[nevents] = thread_data->count[OVERHEAD];
      out_statistic_type[nevents++] = OMP_BURST_STATS_OVERHEAD_COUNT;
    }
  }

  return nevents;
}

/**
 * @brief Retrieves OpenMP statistics with positive values and their corresponding types from a statistics object.
 * 
 * @param stats Pointer to the OpenMP statistics object.
 * @param out_statistic_type Pointer to the array to store statistic types.
 * @param out_values Pointer to the array to store statistic values.
 * @return unsigned int The number of positive values retrieved.
 * 
 * @note The caller must allocate sufficient memory for the output arrays.
 */
unsigned int xtr_stats_OMP_get_positive_values( xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values )
{
  unsigned int nevents = 0;
  
  if (TRACING_OMP_STATISTICS && out_statistic_type != NULL && out_values != NULL)
  {
    stats_omp_thread_data_t *thread_data = stats->data;
    if (thread_data != NULL)
    {
      if (omp_stats_is_reported(OMP_BURST_STATS_TIME_IN_RUNNING) && (out_values[nevents] = thread_data->elapsed_time[RUNNING]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_RUNNING;
      }
      if (omp_stats_is_reported(OMP_BURST_STATS_TIME_IN_SYNC) && (out_values[nevents] = thread_data->elapsed_time[SYNCHRONIZATION]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_SYNC;
      }
      if (omp_stats_is_reported(OMP_BURST_STATS_TIME_IN_OVERHEAD) && (out_values[nevents] = thread_data->elapsed_time[OVERHEAD]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_TIME_IN_OVERHEAD;
      }
      if (omp_stats_is_reported(OMP_BURST_STATS_RUNNING_COUNT) && (out_values[nevents] = thread_data->count[RUNNING]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_RUNNING_COUNT;
      }
      if (omp_stats_is_reported(OMP_BURST_STATS_SYNC_COUNT) && (out_values[nevents] = thread_data->count[SYNCHRONIZATION]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_SYNC_COUNT;
      }
      if (omp_stats_is_reported(OMP_BURST_STATS_OVERHEAD_COUNT) && (out_values[nevents] = thread_data->count[OVERHEAD]) > 0)
      {
        out_statistic_type[nevents++] = OMP_BURST_STATS_OVERHEAD_COUNT;
      }
    }
  }

  return nevents;
}

/**
 * @brief Retrieves the description table with all the ids and their labels.
 * 
 */
stats_info_t *xtr_stats_OMP_get_types_and_descriptions( void )
{
  return (stats_info_t *)&OMP_stats_info;
}

/**
 * UPDATE ROUTINES
 * These routines increase the statistics values of the different counters we keep track for OPENMP
 * These counters are divided into three categories: computation regions, syncronization regions
 * and runtime overhead regions.
 * They only touch the calling thread's accumulator.
*/

/**
 * @brief Closes the region on top of the stack and opens category.
 * 
 * Adds the duration of the enclosing omp region if this call is nested.
 * Creates the region stack on the first entry of the thread.
 */
static void xtr_stats_OMP_region_entry( unsigned int category )
{
  if (TRACING_OMP_STATISTICS)
  {
    xtr_OpenMP_stats_t *thread_stats = omp_stats_get_accumulator();
    if (thread_stats != NULL)
    {
      stats_omp_thread_data_t *thread_data = thread_stats->common_stats_fields.data;
      struct stack *open_regions_stack = thread_stats->open_regions_stack;

      if (open_regions_stack == NULL)
      {
        open_regions_stack = thread_stats->open_regions_stack = newStack();
      }

      if(!isEmpty(open_regions_stack))
      {
        thread_data->elapsed_time[peek(open_regions_stack)] += LAST_READ_TIME - thread_data->begin_time[peek(open_regions_stack)];
        thread_data->count[peek(open_regions_stack)] += 1;
        thread_data->begin_time[peek(open_regions_stack)] = 0;
      }

      push(open_regions_stack, category);

      thread_data->begin_time[category] = LAST_READ_TIME;
    }
  }
}

/**
 * @brief Closes category and reopens the enclosing region, if any.
 * 
 * Increases the accumulated elapsed time and the number of occurrences of category.
 * Does nothing if the thread never entered a region (no region stack yet).
 */
static void xtr_stats_OMP_region_exit( unsigned int category )
{
  if (TRACING_OMP_STATISTICS)
  {
    xtr_OpenMP_stats_t *thread_stats = omp_stats_get_accumulator();
    if (thread_stats != NULL && thread_stats->open_regions_stack != NULL)
    {
      stats_omp_thread_data_t *thread_data = thread_stats->common_stats_fields.data;
      struct stack *open_regions_stack = thread_stats->open_regions_stack;

      if (peek(open_regions_stack) == category && thread_data->begin_time[category] > 0)
      {
        thread_data->elapsed_time[category] += LAST_READ_TIME - thread_data->begin_time[category];
        thread_data->count[category] += 1;
        thread_data->begin_time[category] = 0;
      }
      pop(open_regions_stack);

      if(!isEmpty(open_regions_stack))
      {
        thread_data->begin_time[peek(open_regions_stack)] = LAST_READ_TIME;
      }
    }
  }
}

/**
 * @brief Updates OpenMP statistics upon entering a parallel or outlined region.
 *
 * Adds the duration of the previous omp region if this call is nested.
 */
void xtr_stats_OMP_update_par_OL_entry ( void )
{
  xtr_stats_OMP_region_entry(RUNNING);
}

/**
 * @brief Updates OpenMP statistics upon exiting a parallel or outlined region.
 *
 * increases the accumulated elapsed time and the number of occurrences of outlined regions
 */
void xtr_stats_OMP_update_par_OL_exit ( void )
{
  xtr_stats_OMP_region_exit(RUNNING);
}

/**
 * @brief Updates OpenMP statistics upon entering a synchronization region.
 */
void xtr_stats_OMP_update_synchronization_entry( void )
{
  xtr_stats_OMP_region_entry(SYNCHRONIZATION);
}

/**
 * @brief Updates OpenMP statistics upon exiting a synchronization region.
 */
void xtr_stats_OMP_update_synchronization_exit( void )
{
  xtr_stats_OMP_region_exit(SYNCHRONIZATION);
}

/**
 * @brief Updates OpenMP statistics upon entering a runtime overhead region.
 */
void xtr_stats_OMP_update_overhead_entry( void )
{
  xtr_stats_OMP_region_entry(OVERHEAD);
}

/**
 * @brief Updates OpenMP statistics upon exiting a runtime overhead region.
 */
void xtr_stats_OMP_update_overhead_exit( void )
{
  xtr_stats_OMP_region_exit(OVERHEAD);
}

/**
 * @brief Frees resources allocated for an OpenMP statistics object.
 * 
 * @param stats Pointer to the OpenMP statistics object to be freed.
 * 
 * @note The caller must ensure that the object is no longer needed before calling this function.
 */
void xtr_stats_OMP_free( xtr_runtime_stats_t *stats )
{
  if (stats != NULL)
  {
    xtr_OpenMP_stats_t *omp_stats = (xtr_OpenMP_stats_t *)stats;
    if( omp_stats->open_regions_stack != NULL ) // statistic objects that are copies do not have region stack
    {
      deleteStack(omp_stats->open_regions_stack);
    }
    xfree(omp_stats->common_stats_fields.data);
    xfree(omp_stats);
  }
}

/**
 * @brief Prints the OpenMP statistics of a statistics object for debugging.
 *
 * @param stats Pointer to the OpenMP statistics object to print.
 */
void xtr_print_debug_omp_stats( xtr_runtime_stats_t *stats )
{
#if !defined(DEBUG)
  UNREFERENCED_PARAMETER(stats);
  return;
#else
  stats_omp_thread_data_t *thread_data = NULL;

  if (stats == NULL || stats->data == NULL)
    return;

  thread_data = (stats_omp_thread_data_t *)stats->data;

  DEBUG_MSG("[TID:%d THD:%d] number of syncronizations: %d",
      TASKID, THREADID, thread_data->count[SYNCHRONIZATION]);
  DEBUG_MSG("[TID:%d THD:%d] number of OVERHEAD: %d",
      TASKID, THREADID, thread_data->count[OVERHEAD]);
  DEBUG_MSG("[TID:%d THD:%d] number of RUNNING: %d",
      TASKID, THREADID, thread_data->count[RUNNING]);
  DEBUG_MSG("[TID:%d THD:%d] elapsed time in syncronizations: %llu",
      TASKID, THREADID, (unsigned long long)thread_data->elapsed_time[SYNCHRONIZATION]);
  DEBUG_MSG("[TID:%d THD:%d] elapsed time in OVERHEAD: %llu",
      TASKID, THREADID, (unsigned long long)thread_data->elapsed_time[OVERHEAD]);
  DEBUG_MSG("[TID:%d THD:%d] elapsed time in RUNNING: %llu",
      TASKID, THREADID, (unsigned long long)thread_data->elapsed_time[RUNNING]);
#endif
}
