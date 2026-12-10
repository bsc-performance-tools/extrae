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

#ifndef OMP_STATS_DEFINED
#define OMP_STATS_DEFINED

#include "stats_types.h"
#include "omp_utils.h"
#include "common.h"

/**
 * Enumeration of OpenMP runtime statistic IDs.
 * 
 * These IDs are used to define the types numbering used to emmit
 * the statistics events.
 * Each ID corresponds to a specific OpenMP runtime behavior category.
 */
enum {
  OMP_BURST_STATS_TIME_IN_RUNNING = 0,   // Time spent executing user code
  OMP_BURST_STATS_TIME_IN_SYNC,          // Time spent in synchronization operations
  OMP_BURST_STATS_TIME_IN_OVERHEAD,      // Time spent in OpenMP runtime overhead
  OMP_BURST_STATS_RUNNING_COUNT,         // Number of times user code was executed
  OMP_BURST_STATS_SYNC_COUNT,            // Number of synchronization operations
  OMP_BURST_STATS_OVERHEAD_COUNT,        // Number of overhead operations
  OMP_BURST_STATS_COUNT                  // Total number of statistic types
};


/**
 * Enumeration of OpenMP runtime statistic categories.
 * These categories correspond to how OpenMP calls are represented as states
 * in the new GOMP implementation.
 *
 * The statistics are divided into three main categories and stored in arrays. 
 * This enum is used for indexing this array. 
 */
enum
{
  RUNNING,          // Time spent executing actual work ( outlined parallel regions, tasks, etc.)
  SYNCHRONIZATION,  // Time spent in barriers, critical sections, and other sync operations
  OVERHEAD,         // Time spent in runtime overhead (e.g., task scheduling, region setup)
  N_OMP_CATEGORIES  // Total number of categories
};


/**
 * Structure that holds per-thread OpenMP runtime statistics.
 * 
 * Each field is an array indexed by an OpenMP region category.
 * This allows tracking statistics for different runtime events or phases.
 */
typedef struct stats_omp_thread_data
{
  UINT64 begin_time[N_OMP_CATEGORIES];   // Start time for each OpenMP region category
  UINT64 elapsed_time[N_OMP_CATEGORIES]; // Total accumulated time spent in each region
  int count[N_OMP_CATEGORIES];           // Number of times each region category was entered
} stats_omp_thread_data_t;


/**
 * OpenMP-specific statistics structure.
 * 
 * The first field must be of type 'xtr_runtime_stats_t' to maintain compatibility with the stats manager.
 * 
 * The 'common_stats_fields' field stores the OpenMP runtime statistics of a single thread.
 * Specifically, 'common_stats_fields.data' points to one 'stats_omp_thread_data_t' structure.
 * 
 * The 'open_regions_stack' field tracks the nested OpenMP region calls of that thread.
 * It is only allocated for the live statistics of a thread, snapshots leave it NULL.
 */
typedef struct xtr_OpenMP_stats
{
  xtr_runtime_stats_t common_stats_fields; // Common statistics fields required by the stats manager
  struct stack *open_regions_stack;        // Stack for tracking nested region calls, NULL in snapshots
} xtr_OpenMP_stats_t;


void xtr_stats_OMP_init( void );
void xtr_stats_OMP_change_num_threads( int new_num_threads );
xtr_runtime_stats_t *xtr_stats_OMP_new( void );
void xtr_stats_OMP_reset( xtr_runtime_stats_t *stats );
xtr_runtime_stats_t *xtr_stats_OMP_dup_current_stats( void );
void xtr_stats_OMP_copy( xtr_runtime_stats_t *stats_origin, xtr_runtime_stats_t *stats_destination );
void xtr_stats_OMP_copy_current_stats( xtr_runtime_stats_t *stats_destination );
void xtr_stats_OMP_subtract( xtr_runtime_stats_t *minuend, xtr_runtime_stats_t *subtrahend, xtr_runtime_stats_t *destination );
unsigned int xtr_stats_OMP_get_values( xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values );
unsigned int xtr_stats_OMP_get_positive_values( xtr_runtime_stats_t *stats, INT32 *out_statistic_type, UINT64 *out_values );
stats_info_t *xtr_stats_OMP_get_types_and_descriptions( void );

void xtr_stats_OMP_update_par_OL_entry (void);
void xtr_stats_OMP_update_par_OL_exit (void);
void xtr_stats_OMP_update_synchronization_entry(void);
void xtr_stats_OMP_update_synchronization_exit(void);
void xtr_stats_OMP_update_overhead_entry(void);
void xtr_stats_OMP_update_overhead_exit(void);

void xtr_stats_OMP_free( xtr_runtime_stats_t *stats );
void xtr_stats_OMP_finalize( void );
void xtr_print_debug_omp_stats( xtr_runtime_stats_t *stats );

#endif /* End of OMP_STATS_DEFINED */
