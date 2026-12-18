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

#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "common.h"

#ifdef HAVE_STDIO_H
# include <stdio.h>
#endif
#ifdef HAVE_STDLIB_H
# include <stdlib.h>
#endif
#ifdef HAVE_STRING_H
# include <string.h>
#endif
#ifdef HAVE_UNISTD_H
# include <unistd.h>
#endif
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <time.h>
#include <sys/types.h>
#include <sys/wait.h>

#include <mpi.h>

#include "wrapper.h"
#include "xalloc.h"
#include "mpi_wrapper.h"
#include "mpi_uncore.h"

#if !defined(PATH_MAX)
# define PATH_MAX 4096
#endif

#define UNCORE_HELPER          EXTRAE_BINDIR "/extrae-uncore"
#define UNCORE_READER          EXTRAE_BINDIR "/uncore-service-seq"
#define UNCORE_READER_LIBRARY  EXTRAE_LIBDIR "/libseqtrace.so"
#define UNCORE_READERS_CONFIG  "extrae_uncore.xml"
#define UNCORE_READERS_LINE    "EXTRAE_UNCORE_READERS="

#define UNCORE_READY_FD        3   /* Where each reader writes once it traces */
#define UNCORE_START_TIMEOUT   60  /* Seconds */
#define UNCORE_STOP_TIMEOUT    300 /* Seconds */

extern char **environ;

/* Set by Gather_Nodes_Info */
extern int numNodes;
extern char **TasksNodes;
extern int NodeIndex;
extern int IsFirstRankOnNode;

static int Uncore_active = FALSE;
static int Uncore_readers_per_node = 0;
static char Uncore_readers_config[PATH_MAX];

/* Only at rank 0 */
static char Uncore_config_file[PATH_MAX];
static char Uncore_directory[PATH_MAX];
static int Uncore_merge = FALSE;

/* Only at the first rank of each node */
static pid_t *Uncore_reader_pids = NULL;
static int Uncore_num_readers = 0;


/******************************************************************************
 ***  Uncore_Spawn
 ***  Starts a helper with the application's environment, except for the
 ***  variables that would make it traced, plus the given NAME=value pairs.
 ***  Optionally redirects its stdout to out_fd and gives it ready_fd as
 ***  UNCORE_READY_FD. Returns 0 or the error number.
 ******************************************************************************/
static int Uncore_Spawn (pid_t *pid, char *path, char **argv, char **vars,
	int out_fd, int ready_fd, int close_fd, posix_spawnattr_t *attr)
{
	const char *removed[] = { "LD_PRELOAD", "EXTRAE_SKIP_AUTO_LIBRARY_INITIALIZE", "EXTRAE_APPEND_PID", NULL };
	posix_spawn_file_actions_t actions;
	char **env;
	int i, j, n = 0, num_vars = 0, num_environ = 0, res;

	while (environ[num_environ] != NULL)
		num_environ++;
	while (vars != NULL && vars[num_vars] != NULL)
		num_vars++;

	env = (char **) xmalloc ((num_environ + num_vars + 1) * sizeof(char *));
	for (i = 0; i < num_environ; i++)
	{
		size_t len = strcspn (environ[i], "=");
		int keep = TRUE;

		for (j = 0; removed[j] != NULL && keep; j++)
			keep = !(strlen (removed[j]) == len && strncmp (environ[i], removed[j], len) == 0);
		for (j = 0; j < num_vars && keep; j++)
			keep = !(strcspn (vars[j], "=") == len && strncmp (environ[i], vars[j], len) == 0);
		if (keep)
			env[n++] = environ[i];
	}
	for (j = 0; j < num_vars; j++)
		env[n++] = vars[j];
	env[n] = NULL;

	posix_spawn_file_actions_init (&actions);
	if (close_fd >= 0)
		posix_spawn_file_actions_addclose (&actions, close_fd);
	if (out_fd >= 0)
		posix_spawn_file_actions_adddup2 (&actions, out_fd, STDOUT_FILENO);
	if (ready_fd >= 0)
		posix_spawn_file_actions_adddup2 (&actions, ready_fd, UNCORE_READY_FD);
#if defined(HAVE_POSIX_SPAWN_FILE_ACTIONS_ADDCLOSEFROM_NP)
	/* Do not keep the application's files and sockets open while the readers run */
	posix_spawn_file_actions_addclosefrom_np (&actions, (ready_fd >= 0 ? UNCORE_READY_FD : STDERR_FILENO) + 1);
#else
	if (out_fd >= 0 && out_fd != STDOUT_FILENO)
		posix_spawn_file_actions_addclose (&actions, out_fd);
	if (ready_fd >= 0 && ready_fd != UNCORE_READY_FD)
		posix_spawn_file_actions_addclose (&actions, ready_fd);
#endif

	res = posix_spawn (pid, path, &actions, attr, argv, env);

	posix_spawn_file_actions_destroy (&actions);
	xfree (env);

	return res;
}

/******************************************************************************
 ***  Uncore_Wait
 ***  Returns the exit status of a helper, or -1 if it did not exit normally.
 ***  If the application already reaped it, assumes it ended fine.
 ******************************************************************************/
static int Uncore_Wait (pid_t pid)
{
	int status;

	while (waitpid (pid, &status, 0) < 0)
		if (errno != EINTR)
			return (errno == ECHILD ? 0 : -1);

	return (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
}

/******************************************************************************
 ***  Uncore_Run_Prepare
 ***  Runs extrae-uncore --prepare-readers at rank 0, which finds the counters
 ***  and writes the readers' configuration. Returns the number of readers per
 ***  node, or 0 if they can not be started.
 ******************************************************************************/
static int Uncore_Run_Prepare (void)
{
	char *config_file = getenv ("EXTRAE_CONFIG_FILE");
	char *argv[] = { UNCORE_HELPER, "--prepare-readers", Uncore_readers_config, Uncore_config_file, NULL };
	char buffer[4096];
	char *output = NULL, *line;
	size_t output_len = 0;
	int readers = 0, fd[2];
	pid_t pid;
	ssize_t n;

	if (config_file == NULL)
		config_file = getenv ("MPTRACE_CONFIG_FILE");
	if (config_file == NULL || access (UNCORE_HELPER, X_OK) != 0 || access (UNCORE_READER, X_OK) != 0)
	{
		fprintf (stderr, PACKAGE_NAME": Warning! Uncore counters need EXTRAE_CONFIG_FILE and %s\n", UNCORE_HELPER);
		return 0;
	}
	if (getcwd (Uncore_directory, sizeof(Uncore_directory)) == NULL || pipe (fd) != 0)
	{
		fprintf (stderr, PACKAGE_NAME": Warning! Cannot start the uncore readers (%s)\n", strerror(errno));
		return 0;
	}
	snprintf (Uncore_readers_config, sizeof(Uncore_readers_config), "%s/%s", Uncore_directory, UNCORE_READERS_CONFIG);
	snprintf (Uncore_config_file, sizeof(Uncore_config_file), "%s", config_file);

	if (Uncore_Spawn (&pid, UNCORE_HELPER, argv, NULL, fd[1], -1, fd[0], NULL) != 0)
	{
		fprintf (stderr, PACKAGE_NAME": Warning! Cannot run %s\n", UNCORE_HELPER);
		close (fd[0]);
		close (fd[1]);
		return 0;
	}
	close (fd[1]);

	/* Show its output, which ends with the number of readers */
	while ((n = read (fd[0], buffer, sizeof(buffer))) != 0)
	{
		if (n < 0)
		{
			if (errno == EINTR)
				continue;
			break;
		}
		fwrite (buffer, 1, n, stdout);
		output = (char *) xrealloc (output, output_len + n + 1);
		memcpy (output + output_len, buffer, n);
		output_len += n;
		output[output_len] = '\0';
	}
	fflush (stdout);
	close (fd[0]);

	if (Uncore_Wait (pid) == 0 && output != NULL && (line = strstr (output, UNCORE_READERS_LINE)) != NULL)
		readers = atoi (line + strlen(UNCORE_READERS_LINE));
	xfree (output);

	if (readers <= 0)
		fprintf (stderr, PACKAGE_NAME": Warning! Uncore counters will not be read\n");
	return readers;
}

/******************************************************************************
 ***  Uncore_Readers_Prepare
 ******************************************************************************/
void Uncore_Readers_Prepare (void)
{
	int rank, readers = 0;

	PMPI_Comm_rank (MPI_COMM_WORLD, &rank);

	/* Not when run through extrae-uncore, which starts the readers itself */
	if (rank == 0 && Extrae_get_UncoreRequested() &&
	    getenv ("EXTRAE_UNCORE") == NULL && getenv ("EXTRAE_UNCORE_SERVICE_WORKER") == NULL)
	{
		MPI_Comm parent = MPI_COMM_NULL;
#if defined(MPI_SUPPORTS_MPI_COMM_SPAWN)
		/* Spawned processes are read by the readers of their parents */
		PMPI_Comm_get_parent (&parent);
#endif
		if (parent == MPI_COMM_NULL)
			readers = Uncore_Run_Prepare ();
	}

	PMPI_Bcast (&readers, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if (readers <= 0)
		return;
	PMPI_Bcast (Uncore_readers_config, PATH_MAX, MPI_CHAR, 0, MPI_COMM_WORLD);

	Uncore_active = TRUE;
	Uncore_readers_per_node = readers;

	/* extrae-uncore merges the application's trace with the readers' */
	Uncore_merge = Extrae_get_MergeAfterTracing();
	Extrae_set_MergeAfterTracing (FALSE);
}

/******************************************************************************
 ***  Uncore_Start_Node_Readers
 ******************************************************************************/
static void Uncore_Start_Node_Readers (int rank, unsigned long long sync_time)
{
	posix_spawnattr_t attr;
	sigset_t no_signals, stop_signals;
	time_t deadline;
	int fd[2], ready = 0, i;

	if (pipe (fd) != 0)
	{
		fprintf (stderr, PACKAGE_NAME": Warning! Cannot start the uncore readers on node %s (%s)\n", TasksNodes[rank], strerror(errno));
		return;
	}

	/* The readers stop on SIGTERM, so they must not inherit it blocked or ignored */
	sigemptyset (&no_signals);
	sigemptyset (&stop_signals);
	sigaddset (&stop_signals, SIGTERM);
	sigaddset (&stop_signals, SIGQUIT);
	posix_spawnattr_init (&attr);
	posix_spawnattr_setsigmask (&attr, &no_signals);
	posix_spawnattr_setsigdefault (&attr, &stop_signals);
	posix_spawnattr_setflags (&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);

	Uncore_reader_pids = (pid_t *) xmalloc (Uncore_readers_per_node * sizeof(pid_t));

	for (i = 0; i < Uncore_readers_per_node; i++)
	{
		unsigned taskid = NodeIndex * Uncore_readers_per_node + i;
		char preload[PATH_MAX + 16], config[PATH_MAX + 32], task[64], num_tasks[64];
		char prefix[64], sync[64], ready_fd[64];
		char *vars[] = { preload, config, "EXTRAE_UNCORE_SERVICE_WORKER=1", task,
		  num_tasks, prefix, sync, ready_fd, NULL };
		char *argv[] = { UNCORE_READER, NULL };
		pid_t pid;

		/* Each reader is a task of its own TRACE-UNCORE.<task> trace, and
		   synchronizes with the rank that starts it */
		snprintf (preload, sizeof(preload), "LD_PRELOAD=%s", UNCORE_READER_LIBRARY);
		snprintf (config, sizeof(config), "EXTRAE_CONFIG_FILE=%s", Uncore_readers_config);
		snprintf (task, sizeof(task), "EXTRAE_UNCORE_TASKID=%u", taskid);
		snprintf (num_tasks, sizeof(num_tasks), "EXTRAE_UNCORE_NUM_TASKS=%d", numNodes * Uncore_readers_per_node);
		snprintf (prefix, sizeof(prefix), "EXTRAE_UNCORE_TRACE_PREFIX=TRACE-UNCORE.%u", taskid);
		snprintf (sync, sizeof(sync), "EXTRAE_UNCORE_SYNC_TIME=%llu", sync_time);
		snprintf (ready_fd, sizeof(ready_fd), "EXTRAE_UNCORE_READY_FD=%d", UNCORE_READY_FD);

		if (Uncore_Spawn (&pid, UNCORE_READER, argv, vars, -1, fd[1], fd[0], &attr) == 0)
			Uncore_reader_pids[Uncore_num_readers++] = pid;
		else
			fprintf (stderr, PACKAGE_NAME": Warning! Cannot start uncore reader %u\n", taskid);
	}
	posix_spawnattr_destroy (&attr);
	close (fd[1]);

	/* Wait until every reader writes one byte, or the pipe is closed */
	deadline = time (NULL) + UNCORE_START_TIMEOUT;
	while (ready < Uncore_num_readers && time (NULL) < deadline)
	{
		struct pollfd pfd = { fd[0], POLLIN, 0 };
		char byte;
		ssize_t n;

		if (poll (&pfd, 1, 1000) <= 0)
			continue;
		if ((n = read (fd[0], &byte, 1)) == 1)
			ready++;
		else if (n == 0 || errno != EINTR)
			break;
	}
	close (fd[0]);

	if (ready < Uncore_readers_per_node)
		fprintf (stderr, PACKAGE_NAME": Warning! Only %d of %d uncore readers are tracing on node %s\n", ready, Uncore_readers_per_node, TasksNodes[rank]);
}

/******************************************************************************
 ***  Uncore_Readers_Start
 ******************************************************************************/
void Uncore_Readers_Start (unsigned long long sync_time)
{
	int rank;

	if (!Uncore_active)
		return;

	PMPI_Comm_rank (MPI_COMM_WORLD, &rank);

	if (IsFirstRankOnNode)
		Uncore_Start_Node_Readers (rank, sync_time);

	/* As with extrae-uncore, the application continues once all readers trace */
	PMPI_Barrier (MPI_COMM_WORLD);

	if (rank == 0)
		fprintf (stdout, PACKAGE_NAME": Uncore counters are read by %d process(es) on each of the %d node(s).\n", Uncore_readers_per_node, numNodes);
}

/******************************************************************************
 ***  Uncore_Readers_Stop
 ***  Signals this node's readers, so that they write their traces at the same
 ***  time as the application.
 ******************************************************************************/
void Uncore_Readers_Stop (void)
{
	int i;

	for (i = 0; i < Uncore_num_readers; i++)
	{
		/* If it already ended, its PID may belong to another process */
		if (Uncore_reader_pids[i] > 0 && waitpid (Uncore_reader_pids[i], NULL, WNOHANG) == 0)
			kill (Uncore_reader_pids[i], SIGTERM);
		else
			Uncore_reader_pids[i] = 0;
	}
}

/******************************************************************************
 ***  Uncore_Wait_Readers
 ******************************************************************************/
static void Uncore_Wait_Readers (void)
{
	time_t deadline = time (NULL) + UNCORE_STOP_TIMEOUT;
	struct timespec delay = { 0, 10000000 };
	int pending, i;

	do
	{
		pending = 0;
		for (i = 0; i < Uncore_num_readers; i++)
		{
			if (Uncore_reader_pids[i] <= 0)
				continue;
			if (waitpid (Uncore_reader_pids[i], NULL, WNOHANG) == 0)
				pending++;
			else
				Uncore_reader_pids[i] = 0;
		}
		if (pending > 0)
			nanosleep (&delay, NULL);
	} while (pending > 0 && time (NULL) < deadline);

	for (i = 0; i < Uncore_num_readers; i++)
	{
		if (Uncore_reader_pids[i] > 0)
		{
			fprintf (stderr, PACKAGE_NAME": Warning! Uncore reader %d did not end, killing it\n", Uncore_reader_pids[i]);
			kill (Uncore_reader_pids[i], SIGKILL);
			waitpid (Uncore_reader_pids[i], NULL, 0);
		}
	}

	xfree (Uncore_reader_pids);
	Uncore_reader_pids = NULL;
	Uncore_num_readers = 0;
}

/******************************************************************************
 ***  Uncore_Readers_Finish
 ***  Called by all ranks once they have written their traces. Rank 0 runs
 ***  extrae-uncore --finish-readers to gather the readers' traces and merge
 ***  them with the application's.
 ******************************************************************************/
void Uncore_Readers_Finish (void)
{
	int rank;

	if (!Uncore_active)
		return;
	Uncore_active = FALSE;

	Uncore_Readers_Stop ();
	Uncore_Wait_Readers ();
	PMPI_Barrier (MPI_COMM_WORLD);

	PMPI_Comm_rank (MPI_COMM_WORLD, &rank);
	if (rank == 0)
	{
		char *mpits = Extrae_core_get_mpits_file_name();
		char num_readers[32];
		char *argv[] = { UNCORE_HELPER, "--finish-readers", num_readers, "--directory", Uncore_directory,
		  "--app-mpits", (mpits != NULL ? mpits : "TRACE.mpits"), Uncore_config_file, NULL, NULL };
		pid_t pid;

		snprintf (num_readers, sizeof(num_readers), "%d", numNodes * Uncore_readers_per_node);
		if (Uncore_merge)
		{
			argv[8] = argv[7];
			argv[7] = "--merge";
		}

		fflush (stdout);
		fflush (stderr);
		if (Uncore_Spawn (&pid, UNCORE_HELPER, argv, NULL, -1, -1, -1, NULL) != 0 || Uncore_Wait (pid) != 0)
			fprintf (stderr, PACKAGE_NAME": Warning! Could not gather the traces of the uncore readers\n");
	}
}
