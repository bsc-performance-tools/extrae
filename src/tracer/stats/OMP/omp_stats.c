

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
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "omp_stats.h"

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
 * Registry with the live statistics object of every thread, indexed by thread id.
 * It is only accessed when a thread creates its object, when the number of threads
 * grows and at finalization, always holding 'omp_stats_global_mtx'.
 */
static xtr_OpenMP_stats_t **omp_stats_global = NULL;
static unsigned int omp_stats_global_size = 0;
static pthread_mutex_t omp_stats_global_mtx = PTHREAD_MUTEX_INITIALIZER;

/**
 * Cache of the live statistics of the calling thread, that is, its entry in 'omp_stats_global'.
 * The statistics belong to the thread id, which may move to another OS thread
 * (OpenMP team ids), so the cache is only valid for 'omp_stats_tls_threadid'.
 */
static __thread xtr_OpenMP_stats_t *omp_stats_tls = NULL;
static __thread unsigned int omp_stats_tls_threadid = 0;

/**
 * @brief Returns the live statistics of the calling thread, creating them on first use.
 *
 * The live statistics own the stack that tracks the nested regions of the thread.
 *
 * @return xtr_OpenMP_stats_t* The calling thread's statistics, or NULL if the module is not
 *         initialized or the registry does not cover the calling thread yet.
 */
static xtr_OpenMP_stats_t *xtr_stats_OMP_get_thread_stats(void)
{
  unsigned int threadid = THREADID;

  if (omp_stats_tls == NULL || omp_stats_tls_threadid != threadid)
  {
    xtr_OpenMP_stats_t *thread_stats = NULL;

    pthread_mutex_lock(&omp_stats_global_mtx);
    if (omp_stats_global != NULL && threadid < omp_stats_global_size)
    {
      if (omp_stats_global[threadid] == NULL)
      {
        omp_stats_global[threadid] = (xtr_OpenMP_stats_t *)xtr_stats_OMP_new();
        omp_stats_global[threadid]->open_regions_stack = newStack();
      }
      thread_stats = omp_stats_global[threadid];
    }
    pthread_mutex_unlock(&omp_stats_global_mtx);

    omp_stats_tls = thread_stats;
    omp_stats_tls_threadid = threadid;
  }
  return omp_stats_tls;
}

/**
 * @brief Returns whether the statistic 'id' has been selected to be emitted.
 */
static inline int omp_stats_is_reported(int id)
{
	return OMP_stats_info[id].report_enabled;
}

/**
 * @brief Initializes OpenMP statistics.
 *
 * Allocates the registry that holds the live statistics of every thread.
 * Each thread creates its own statistics object the first time it uses it.
 */
void xtr_stats_OMP_init( void )
{
  pthread_mutex_lock(&omp_stats_global_mtx);
  if (omp_stats_global == NULL)
  {
    omp_stats_global_size = Backend_getMaximumOfThreads();
    omp_stats_global = xmalloc_and_zero(sizeof(xtr_OpenMP_stats_t *) * omp_stats_global_size);
  }
  pthread_mutex_unlock(&omp_stats_global_mtx);
}

/**
 * @brief Creates a new OpenMP statistics object.
 * 
 * This function allocates memory and initializes the OpenMP statistics of a single thread.
 * The region stack is not allocated, since only the live statistics of a thread use it.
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
 * @brief Grows the registry of per-thread OpenMP statistics to accommodate a new number of threads.
 * 
 * Only the registry grows; the new threads create their statistics objects on first use.
 *
 * @param new_num_threads The new number of threads to allocate resources for.
 */
void xtr_stats_OMP_change_num_threads( int new_num_threads )
{
  pthread_mutex_lock(&omp_stats_global_mtx);
  if (omp_stats_global != NULL && new_num_threads > 0 && (unsigned int)new_num_threads > omp_stats_global_size)
  {
    omp_stats_global = xrealloc(omp_stats_global, sizeof(xtr_OpenMP_stats_t *) * new_num_threads);
    memset(&omp_stats_global[omp_stats_global_size], 0, (new_num_threads - omp_stats_global_size) * sizeof(xtr_OpenMP_stats_t *));
    omp_stats_global_size = new_num_threads;
  }
  pthread_mutex_unlock(&omp_stats_global_mtx);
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
 * @brief Creates a snapshot of the calling thread's OpenMP statistics.
 * 
 * It does not copy the stack since stacks are only used internally to count.
 *
 * @return xtr_runtime_stats_t* Pointer to the new statistics object. It is zeroed if the
 *         calling thread has no statistics.
 *
 * @note The caller must release the returned object with xtr_stats_OMP_free.
 */
xtr_runtime_stats_t *xtr_stats_OMP_dup_current_stats( void )
{
  xtr_runtime_stats_t *new_omp_stats = xtr_stats_OMP_new();

  xtr_stats_OMP_copy_current_stats(new_omp_stats);
  return new_omp_stats;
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
 * @brief Copies the calling thread's OpenMP statistics into a statistics object.
 * 
 * Creates the calling thread's statistics if this is its first use. The destination
 * is zeroed if the calling thread has no statistics.
 * 
 * @param stats_destination Pointer to the destination OpenMP statistics object.
 */
void xtr_stats_OMP_copy_current_stats( xtr_runtime_stats_t *stats_destination )
{
  xtr_OpenMP_stats_t *thread_stats = xtr_stats_OMP_get_thread_stats();

  if (thread_stats != NULL)
  {
    xtr_stats_OMP_copy((xtr_runtime_stats_t *)thread_stats, stats_destination);
  }
  else
  {
    xtr_stats_OMP_reset(stats_destination);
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
 * They only touch the calling thread's statistics, cached in 'omp_stats_tls'.
*/

/**
 * @brief Closes the region on top of the stack and opens category.
 * 
 * Adds the duration of the enclosing omp region if this call is nested.
 */
static void xtr_stats_OMP_region_entry( unsigned int category )
{
  if (TRACING_OMP_STATISTICS)
  {
    xtr_OpenMP_stats_t *thread_stats = xtr_stats_OMP_get_thread_stats();
    if (thread_stats != NULL)
    {
      stats_omp_thread_data_t *thread_data = thread_stats->common_stats_fields.data;
      struct stack *open_regions_stack = thread_stats->open_regions_stack;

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
 */
static void xtr_stats_OMP_region_exit( unsigned int category )
{
  if (TRACING_OMP_STATISTICS)
  {
    xtr_OpenMP_stats_t *thread_stats = xtr_stats_OMP_get_thread_stats();
    if (thread_stats != NULL)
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
 * @brief Frees the live OpenMP statistics of every thread and the registry that holds them.
 *
 * @note No thread may update OpenMP statistics after this call.
 */
void xtr_stats_OMP_finalize( void )
{
  pthread_mutex_lock(&omp_stats_global_mtx);
  for (unsigned int i = 0; i < omp_stats_global_size; ++i)
  {
    xtr_stats_OMP_free((xtr_runtime_stats_t *)omp_stats_global[i]);
  }
  xfree(omp_stats_global);
  omp_stats_global_size = 0;
  pthread_mutex_unlock(&omp_stats_global_mtx);

  omp_stats_tls = NULL;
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
