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

#if defined(NEW_OMP_SUPPORT)
#include <omp.h>
#include "omp_events.h"
#endif

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "burst_mode.h"
#include "change_mode.h"
#include "clock.h"
#include "common.h"
#include "events.h"
#include "io_probe.h"
#include "malloc_probe.h"
#include "stats_module.h"
#include "syscall_probe.h"
#include "taskid.h"
#include "threadid.h"
#include "trace_hwc.h"
#include "trace_macros.h"
#include "xalloc.h"
#include "misc_wrapper.h"

/************************************************************************************************\
 *                                      BURST MODE MODULE                                       *
 ************************************************************************************************
 * This file contains the Burst Tracing Mode API. This mode allows to reduce the trace file size
 * by tracing only significant computations (bursts) while discarding the smaller ones, as well as
 * accumulating any MPI or OpenMP activity that occurs between these significant computations as
 * statistics reported alongside them. 
 * 
 * For MPI, the burst is defined between calls to the MPI runtime. For OpenMP, there are two ways
 * to define a burst: 1) Consider each chunk of work inside a parallel (this is the default mode),
 * and 2) Consider the whole parallel as a single running burst (this requires enabling the
 * "summarization" mode, see more below). In hybrid MPI+OpenMP scenarios, a valid burst can also be
 * delimited by calls between both runtimes (e.g., from the last MPI call to the next OpenMP
 * parallel).
 * In summarization mode, if a significant burst is found within a parallel outlined
 * region, that region will be discarded, as the purpose of this feature is to provide detail when
 * the burst alone is insufficient.
 * To apply the filtering, the threshold present in the XML configuration file is
 * used.
 * The BURST mode replaces the DETAIL tracing mode by implementing the following changes: In MPI,
 * within the TRACE_MPIEVENT macro, instead of inserting a buffer event, we call xtr_burst_begin
 * and xtr_burst_end (see trace_macros_mpi.h). In OpenMP, all probes are replaced by their burst 
 * counterparts, which make the aforementioned calls (see gomp_probes_burst.c). 
 *
 * The burst state of each thread id lives in 'burst_info_global' and is created the first time
 * that thread id enters any of the xtr_burst_* entry points. The calling thread caches its
 * state in 'burst_info_tls', so the entry points do not touch the shared Registry.
 */

static int burst_initialized = FALSE;

/**
 * Region identifiers to keep track from which region were events last emmited.
  */
enum
{
  BURST_REGION,
  PARALLEL_REGION,
};

/**
 * Structure containing per-thread data required for operating in burst mode
 * to track timing and region state information
 * during execution of burst and parallel code regions.
 */
typedef struct burst_mode_st
{
  iotimer_t burst_begin_time;     // Timestamp marking the start of a burst region
  iotimer_t parallel_begin_time;  // Timestamp marking the start of a summarized parallel region
  iotimer_t last_traced_time;     // Timestamp of the last emitted event
  int in_summarization_region;    // Flag indicating whether currently in a summarization region
  int last_traced_region;         // Flag indicating if the last emitted event was from a burst or parallel region
  func_ptr_t cbk_address;         // Pointer to the outlined routine for function name and line retrieval
  xtr_stats_t *stats_at_burst_begin;       // Statistics of the thread at the start of the current burst
  xtr_stats_t *stats_at_parallel_OL_entry; // Statistics of the thread at the start of the summarized parallel region
  xtr_stats_t *stats_at_last_traced;       // Statistics of the thread when its statistics were last emitted
  xtr_stats_t *delta_stats;                // Last emitted statistics differences, used to avoid duplicated zeros
} burst_mode_st;

/**
 * Registry with the burst state of every thread, indexed by thread id.
 * It is only accessed when a thread creates its state, when the number of threads
 * grows, and when visiting all threads, always holding 'burst_info_global_mtx'.
 */
static burst_mode_st **burst_info_global = NULL;
static int burst_info_size = 0;
static pthread_mutex_t burst_info_global_mtx = PTHREAD_MUTEX_INITIALIZER;

/**
 * Cache of the burst state of the calling thread, that is, its entry in 'burst_info_global'.
 * The state belongs to the thread id, since it follows the events written to that thread's
 * buffer, and a thread id may move to another OS thread, therefore the
 * cache is only valid while the calling thread id is 'burst_info_tls_threadid'.
 */
static __thread burst_mode_st *burst_info_tls = NULL;
static __thread int burst_info_tls_threadid = 0;

/**
 * Paraver type base of the statistics of each runtime.
*/
static const INT32 base_types[NUM_STATS_GROUPS] =
{
  [MPI_STATS_GROUP] = MPI_BURST_STATS_BASE,
  [OMP_STATS_GROUP] = OMP_BURST_STATS_BASE,
};

static void xtr_burst_trace_statistics(xtr_stats_t *begin_stats, xtr_stats_t *end_stats, xtr_stats_t *delta_stats_io, int threadid, int begin_stats_is_from_parallelOL, iotimer_t begin_time, iotimer_t end_time);

/**
 * @brief Allocates the burst state of the calling thread.
 *
 * The statistics snapshots start at zero, so the first burst of the thread reports
 * all the statistics accumulated before it.
 */
static burst_mode_st *xtr_burst_new_thread_info(void)
{
  burst_mode_st *info = xmalloc_and_zero(sizeof(burst_mode_st));

  info->stats_at_burst_begin = xtr_stats_dup_current_stats();
  info->stats_at_parallel_OL_entry = xtr_stats_dup_current_stats();
  info->stats_at_last_traced = xtr_stats_dup_current_stats();
  info->delta_stats = xtr_stats_dup_current_stats();

  xtr_stats_reset(info->stats_at_burst_begin);
  xtr_stats_reset(info->stats_at_parallel_OL_entry);
  xtr_stats_reset(info->stats_at_last_traced);
  xtr_stats_reset(info->delta_stats);

  return info;
}

/**
 * @brief Releases the burst state of a thread.
 */
static void xtr_burst_free_thread_info(burst_mode_st *info)
{
  xtr_stats_free(info->stats_at_burst_begin);
  xtr_stats_free(info->stats_at_parallel_OL_entry);
  xtr_stats_free(info->stats_at_last_traced);
  xtr_stats_free(info->delta_stats);
  xfree(info);
}

/**
 * @brief Looks up the burst state of threadid in the registry and caches it.
 *
 * Creates the state if threadid does not have one yet.
 *
 * @param threadid The calling thread id.
 * @return burst_mode_st* The state of threadid, or NULL if the registry does not
 *         cover threadid yet.
 */
static burst_mode_st *xtr_burst_init_thread_info(int threadid)
{
  burst_mode_st *info = NULL;

  pthread_mutex_lock(&burst_info_global_mtx);
  if (burst_info_global != NULL && threadid >= 0 && threadid < burst_info_size)
  {
    if (burst_info_global[threadid] == NULL)
    {
      burst_info_global[threadid] = xtr_burst_new_thread_info();
    }
    info = burst_info_global[threadid];
  }
  pthread_mutex_unlock(&burst_info_global_mtx);

  burst_info_tls = info;
  burst_info_tls_threadid = threadid;
  return info;
}

/**
 * @brief Returns the burst state of the calling thread, creating it on first use.
 *
 * @param threadid The calling thread id.
 */
static inline burst_mode_st *xtr_burst_get_thread_info(int threadid)
{
  if (burst_info_tls != NULL && burst_info_tls_threadid == threadid)
    return burst_info_tls;
  return xtr_burst_init_thread_info(threadid);
}

/**
 * @brief module initializer
 * 
 * Allocates the registry of per-thread burst states.
 * Initializes the statistic module.
 * Defines the types and labels for all the statistics in use.
 * Disables other types of tracing that would conflict with the burst mode.
 */
void xtr_burst_init ( void )
{
  stats_info_t **stats_descriptions = NULL;

  if ( burst_initialized ) return;

  pthread_mutex_lock(&burst_info_global_mtx);
  burst_info_size = Backend_getMaximumOfThreads();
  burst_info_global = xmalloc_and_zero(burst_info_size * sizeof(burst_mode_st *));
  pthread_mutex_unlock(&burst_info_global_mtx);

  xtr_stats_initialize();

  stats_descriptions = xtr_stats_get_description_table();
  for(int i = 0; i < NUM_STATS_GROUPS; i++)
  {
    if(stats_descriptions[i] != NULL)
    {
      for(int j = 0; stats_descriptions[i][j].id != -1; j++)
      {
        Extrae_define_event_type_Wrapper(stats_descriptions[i][j].id + base_types[i], stats_descriptions[i][j].description, 0, NULL, NULL);
      }
    }
  }

  Extrae_set_trace_io(FALSE);
  Extrae_set_trace_malloc(FALSE);
  Extrae_set_pthread_tracing(FALSE);
  Extrae_set_trace_syscall(FALSE);
  burst_initialized = TRUE;
}

/**
 * @brief Grows the registry of per-thread burst states to handle an increased number of threads.
 * 
 * The new threads create their burst state on first use, so only the registry grows.
 * The additional entries are initialized to NULL.
 * 
 * @param new_num_threads The new number of threads.
 */
void xtr_burst_realloc(int new_num_threads)
{
  pthread_mutex_lock(&burst_info_global_mtx);
  if (burst_initialized && burst_info_global != NULL && new_num_threads > burst_info_size)
  {
    burst_info_global = xrealloc(burst_info_global, new_num_threads * sizeof(burst_mode_st *));
    memset(&burst_info_global[burst_info_size], 0, (new_num_threads - burst_info_size) * sizeof(burst_mode_st *));
    burst_info_size = new_num_threads;
  }
  pthread_mutex_unlock(&burst_info_global_mtx);
}

/**
 * @brief starts a burst region for the current thread
 * 
 * This function initiates a new burst for the current thread. 
 * Checks if burst mode is activated.
 * Sets an initial time for 'last_traced_time'.
 * Records the opening time of the current burst. (We are exiting a runtime call)
 * 
 * Copies the current statistics to a designated statistics object.
 * Accumulates HW counter values.
 * (The statistics and HWC will be reported at the burst exit if the burst is not discarded)
 */
void xtr_burst_begin( void )
{
  int threadid = THREADID;
  burst_mode_st *info = NULL;

  if (CURRENT_TRACE_MODE(threadid) != TRACE_MODE_BURST || !burst_initialized)
    return;

  if ((info = xtr_burst_get_thread_info(threadid)) == NULL)
    return;

  if (info->last_traced_time == 0) info->last_traced_time = LAST_READ_TIME;

  info->burst_begin_time = LAST_READ_TIME;

  xtr_stats_copy_current_stats(info->stats_at_burst_begin);
  HARDWARE_COUNTERS_ACCUMULATE(threadid, info->burst_begin_time);
}


/**
 * @brief Ends the current burst region
 *
 * Retrieves the burst begin and end times.
 * Checks if burst mode is activated, initialized and if the duration of the current burst
 * is greater than the configured threshold.
 * Traces the accumulated statistics until the begining of the current burst region.
 * Traces the 'burst begin event' along with the accumulated HW counters until the begining of the current burst region.
 * Changes the HW set if configured.
 * Traces the 'burst end event'.
 * Resets the acumulated HW counter.
 * Updates burst information for the thread, including the last traced region and time.
 * Copies current statistics to `stats_at_last_traced`.
 * 
 * @details
 * 
 * The calculation of the statistics of the region is done by subtracting the statistics
 * read at the last time they were reported from the ones read at the burst entry.
 * 
 * These statistics are emmited at the burst region begin time alongside with their matching 
 * 0s at the time of the last burst exit point traced.
 * 
 * The order of operations guarantees that resulting events are 
 * cronologically ordered in the resulting trace.
 * 
 * It sets 'in_summarization_region' to FALSE to forbbid the next closing parallel_OL 
 * to report statistics.
 * 
 * @return int Returns `TRUE` if the burst has been traced, `FALSE` otherwise.
 */
int xtr_burst_end( void )
{
  int threadid = THREADID;
  burst_mode_st *info = NULL;
  iotimer_t begin_time = 0;
  iotimer_t end_time = 0;

  if (CURRENT_TRACE_MODE(threadid) != TRACE_MODE_BURST || !burst_initialized)
    return FALSE;

  if ((info = xtr_burst_get_thread_info(threadid)) == NULL)
    return FALSE;

  begin_time = info->burst_begin_time;
  end_time = LAST_READ_TIME;

  if (begin_time == 0 || (end_time - begin_time) <= MINIMUM_BURST_DURATION)
    return FALSE;

  xtr_burst_trace_statistics(info->stats_at_last_traced, info->stats_at_burst_begin, info->delta_stats, threadid, info->last_traced_region == PARALLEL_REGION, info->last_traced_time, begin_time);

  TRACE_EVENTAND_ACCUMULATEDCOUNTERS(begin_time, CPU_BURST_EV, EVT_BEGIN);
  HARDWARE_COUNTERS_CHANGE(end_time, threadid);
  TRACE_EVENTANDCOUNTERS(end_time, CPU_BURST_EV, EVT_END, TRUE);
  ACCUMULATED_COUNTERS_RESET(threadid);

  info->last_traced_region = BURST_REGION;
  info->last_traced_time = end_time;
  info->in_summarization_region = FALSE;

  xtr_stats_copy_current_stats(info->stats_at_last_traced);

  return TRUE;
}

/**
 * @brief Traces the difference of the statistics between the beginning and end of a burst region.
 * 
 * This function calculates and records the statistics between the start and 
 * end of a burst region for a given thread.
 *
 * @param begin_stats Statistics at the beginning of the burst.
 * @param end_stats Statistics at the end of the burst.
 * @param delta_stats_io Input Output paramenter. 
 *                       As input it stores the last emited statistics.
 *                       As output it will store the subtraction result for future consulting.
 *                       It must not be begin_stats nor end_stats, otherwise the input is lost.
 * @param threadid The ID of the thread for which statistics are being traced.
 * @param begin_stats_is_from_parallelOL Flag indicating if the statistics from the beginning of the burst have been taken from the beggining of a parallel outlined region(summarization mode).
 * @param begin_time The timestamp marking the beginning of the burst region.
 * @param end_time The timestamp marking the end of the burst region.
 *
 * @details
 * The retrieval of the last traced types is necessary in a burst region that follows a parallel OL region because when the 
 * summarization mode is activated statistics are reported at the beginning and end of the parallel region, 
 * and we don't want to have two events, values and zeros, at the same timestamp. Therefore we retrieve 
 * the types previously emmited and avoid to emmit zeros for them.
 */
static void xtr_burst_trace_statistics(xtr_stats_t *begin_stats, xtr_stats_t *end_stats, xtr_stats_t *delta_stats_io, int threadid, int begin_stats_is_from_parallelOL, iotimer_t begin_time, iotimer_t end_time)
{
  int i = 0, j = 0, k = 0;

 // Declares arrays that will hold the types and values to be traced.
  int num_last_traced_stats[NUM_STATS_GROUPS] = {0};
  INT32 last_traced_types[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};
  UINT64 last_traced_values[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};

  int num_current_stats[NUM_STATS_GROUPS] = {0};
  INT32 current_types[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};
  UINT64 current_values[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};

  int num_zero_stats[NUM_STATS_GROUPS] = {0};
  INT32 zero_stats_types[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};
  UINT64 zero_stats_values[NUM_STATS_GROUPS][STATS_SIZE_PER_GROUP] = {0};

  if(begin_time == end_time)
    return;

 // If 'begin_stats' has been taken in the OL parallel(summarization mode),
 // retrieves its statistics types and values and stores them in 'last_traced_xx'.
  if(begin_stats_is_from_parallelOL)
  {
    xtr_stats_get_values(delta_stats_io, num_last_traced_stats, last_traced_types, last_traced_values);
  }

 // Subtracts the begin and end statistics to obtain the ones within the region.
 // Selects types that were not emited at 'begin_time' and fills 'zero_stats_types' with them,
 // then traces these types with value 0.
  xtr_stats_subtract(end_stats, begin_stats, delta_stats_io);
  xtr_stats_get_values(delta_stats_io, num_current_stats, current_types, current_values);

  // emits the matching types and 0s of the current statistics
  for(i=0; i <NUM_STATS_GROUPS; ++i)
  {
    for (j = 0; j < num_current_stats[i]; ++j)
    {
      for (k = 0; k < num_last_traced_stats[i]; ++k)
      {
        if(current_types[i][j] == last_traced_types[i][k])
          break;
      }

      if(k == num_last_traced_stats[i])
        zero_stats_types[i][num_zero_stats[i]++] = current_types[i][j] + base_types[i];

      //convert to paraver type
      current_types[i][j] += base_types[i];
    }

    if(num_zero_stats[i] > 0)
    {
      THREAD_TRACE_N_EVENTS(threadid, begin_time, num_zero_stats[i], zero_stats_types[i], zero_stats_values[i]);
    }
  }

  // Traces the current calculated statistics emmiting their types and their values.
  //separated loops to preserve order time in buffer insertions
  for(i = 0; i < NUM_STATS_GROUPS; ++i)
  {
    if(num_current_stats[i] > 0)
    {
      THREAD_TRACE_N_EVENTS(threadid, end_time, num_current_stats[i] , current_types[i], current_values[i]);
    }
  }
}

#if defined(NEW_OMP_SUPPORT)
/**
 * @brief Records the entry point into a burst parallel region.
 * 
 * This function logs the entry into a parallel region for the current thread. 
 * Performing the following operations:
 * - Records the parallel region begin time.
 * - Sets the summarization region status to true.
 * - Stores the callback function address.
 * - Copies the current statistics to `stats_at_parallel_OL_entry`.
 *
 * @param function_address The address of the function at the entry point.
 */
void xtr_burst_parallel_OL_entry( void * function_address )
{
  int threadid = THREADID;
  burst_mode_st *info = NULL;

  if (CURRENT_TRACE_MODE(threadid) != TRACE_MODE_BURST || !burst_initialized || !OMP_SUMMARIZATION_ENABLED || omp_get_level() > 1)
    return;

  if ((info = xtr_burst_get_thread_info(threadid)) == NULL)
    return;

  info->parallel_begin_time = LAST_READ_TIME;
  info->in_summarization_region = TRUE;
  info->cbk_address = function_address;

  xtr_stats_copy_current_stats(info->stats_at_parallel_OL_entry);
}

/**
 * @brief Records the exit point from a parallel burst region
 *
 * The function performs the following operations:
 * - Retrieves the entry and exit times for the parallel region.
 * - Verifies that the duration of the parallel region exceeds the minimum burst duration.
 * - Traces statistics for the period from the last traced time to the parallel entry time.
 * - Traces the function address of the current parallel region.
 * - Traces statistics for the period from the parallel entry time to the parallel exit time.
 * - Updates the thread's last traced region and time.
 * - Marks the thread as no longer being in a summarization region.
 * - Leaves the current statistics in `stats_at_last_traced`.
 *
 */
void xtr_burst_parallel_OL_exit( void )
{
  int threadid = THREADID;
  burst_mode_st *info = NULL;
  iotimer_t parallel_OL_entry_time = 0;
  iotimer_t parallel_OL_exit_time = 0;

  if (CURRENT_TRACE_MODE(threadid) != TRACE_MODE_BURST || !burst_initialized || !OMP_SUMMARIZATION_ENABLED || omp_get_level() > 1)
    return;

  if ((info = xtr_burst_get_thread_info(threadid)) == NULL)
    return;

  parallel_OL_entry_time = info->parallel_begin_time;
  parallel_OL_exit_time = LAST_READ_TIME;

  if (info->in_summarization_region == FALSE || (parallel_OL_exit_time - parallel_OL_entry_time) <= MINIMUM_BURST_DURATION)
    return;

  xtr_burst_trace_statistics(info->stats_at_last_traced, info->stats_at_parallel_OL_entry, info->delta_stats, threadid, info->last_traced_region == PARALLEL_REGION, info->last_traced_time, parallel_OL_entry_time);
  Extrae_OpenMP_Outlined_Entry_At(parallel_OL_entry_time, info->cbk_address);

  // 'stats_at_last_traced' is not read anymore, so it holds the statistics at the parallel exit.
  // 'delta_stats' must keep the values just emitted at 'parallel_OL_entry_time' to avoid emitting zeros for them.
  xtr_stats_copy_current_stats(info->stats_at_last_traced);
  xtr_burst_trace_statistics(info->stats_at_parallel_OL_entry, info->stats_at_last_traced, info->delta_stats, threadid, TRUE, parallel_OL_entry_time, parallel_OL_exit_time);
  Extrae_OpenMP_Outlined_Exit_At(parallel_OL_exit_time);

  info->last_traced_region = PARALLEL_REGION;
  info->last_traced_time = parallel_OL_exit_time;
  info->in_summarization_region = FALSE;
}
#endif

/**
 * @brief Emits the statistics of a thread pending since its last traced region.
 *
 * Closes the open burst of threadid at its begin time, emitting the statistics
 * and hardware counters accumulated until then.
 *
 * @return int TRUE if anything was emitted, FALSE otherwise.
 */
static int xtr_burst_emit_pending_statistics(burst_mode_st *info, int threadid)
{
  if (info->last_traced_time >= info->burst_begin_time)
    return FALSE;

  xtr_burst_trace_statistics(info->stats_at_last_traced, info->stats_at_burst_begin, info->delta_stats, threadid, info->last_traced_region == PARALLEL_REGION, info->last_traced_time, info->burst_begin_time);

  THREAD_TRACE_EVENTAND_ACCUMULATEDCOUNTERS(threadid, info->burst_begin_time, CPU_BURST_EV, EVT_END);
  ACCUMULATED_COUNTERS_RESET(threadid);

  return TRUE;
}

/**
 * @brief Finalizes the burst mode tracing for all threads.
 * 
 * This function finalizes the burst mode tracing by performing cleanup operations
 * and ensuring that all remaining burst mode statistics are properly traced and recorded.
 * It deinitializes the burst mode and frees allocated resources.
 *
 * @note It reads the state of every thread, so call it only when no other thread
 *       is inside the burst mode entry points.
 */
void xtr_burst_finalize (void)
{
  if( !burst_initialized ) return;

  burst_initialized = FALSE;

  pthread_mutex_lock(&burst_info_global_mtx);
  for (int threadid = 0; threadid < burst_info_size; ++threadid)
  {
    burst_mode_st *info = burst_info_global[threadid];

    if (info != NULL)
    {
      xtr_burst_emit_pending_statistics(info, threadid);
      xtr_burst_free_thread_info(info);
      burst_info_global[threadid] = NULL;
    }
  }
  xfree(burst_info_global);
  burst_info_size = 0;
  pthread_mutex_unlock(&burst_info_global_mtx);

  burst_info_tls = NULL;

  xtr_stats_finalize();
}

/**
 * @brief Emits accumulated statistics for all active threads.
 * 
 * This function forces the emission of all currently accumulated burst-related 
 * statistics, including runtime metrics and hardware counters, for each thread.
 */
void xtr_burst_emit_statistics (void)
{
  if( !burst_initialized )
    return;

  pthread_mutex_lock(&burst_info_global_mtx);
  for (int threadid = 0; threadid < burst_info_size; ++threadid)
  {
    burst_mode_st *info = burst_info_global[threadid];

    if (info != NULL && xtr_burst_emit_pending_statistics(info, threadid))
    {
      info->last_traced_region = BURST_REGION;
      info->last_traced_time = info->burst_begin_time;
      xtr_stats_copyto(info->stats_at_burst_begin, info->stats_at_last_traced);
    }
  }
  pthread_mutex_unlock(&burst_info_global_mtx);
}
