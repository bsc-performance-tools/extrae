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

#pragma once

/**
 * runtime groups
 */
enum stats_group
{
  WRONG_STATS_GROUP = -1,
  MPI_STATS_GROUP,
  OMP_STATS_GROUP,
  NUM_STATS_GROUPS
};

/**
 * Value for the 'num_metrics' argument of 'xtr_stats_set_metrics_to_report'
 * that selects every statistic of a runtime group.
 */
#define ENABLE_ALL_METRICS -1

/**
 * Base structure of a single runtime's statistics for one thread.
 * 
 * This structure must be the first field in any runtime-specific
 * statistics structure. This design allows access to the common
 * fields defined here without requiring explicit casting.
 * 
 * A runtime statistics object serves three purposes:
 * 1. As part of a thread's accumulator, to count the thread's activity as it happens.
 * 2. As a snapshot, to store the accumulated statistics of one thread at a given point in time.
 * 3. To store the differences (deltas) between two snapshots captured at different timestamps.
 */
typedef struct xtr_runtime_stats
{
  enum stats_group category; // Indicates the runtime category/type
  void *data;                // Pointer to the runtime-specific data of one thread
} xtr_runtime_stats_t;

/**
 * Statistics of all the runtimes for one thread.
 *
 * Each slot is indexed by 'enum stats_group' and is NULL when that
 * runtime's statistics are disabled.
 *
 * Used for the accumulator of a thread, stored in the 'stats' field of its thread data,
 * and for the snapshots and deltas taken from it (see stats_module.c).
 */
typedef struct xtr_stats
{
  xtr_runtime_stats_t *slots[NUM_STATS_GROUPS];
} xtr_stats_t;


/**
 * Used to create a table with all the statistics ids of a runtime and their descriptions
 */
typedef struct stats_info
{
	int id;
	char *name;          // Identifier used to select the statistic from the XML
	char *description;   // Label written to the PCF
	int report_enabled;  // TRUE if the statistic is emitted into the trace
} stats_info_t;
