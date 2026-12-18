#if defined(__linux__)
# define _GNU_SOURCE
# include <sched.h>
#endif
#include <unistd.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
#include <dlfcn.h>

//#define DEBUG

#if defined(DEBUG)
# define debug_msg(stream, fmt, ...) fprintf(stream, fmt, ##__VA_ARGS__)
#else
# define debug_msg(stream, fmt, ...)
#endif

volatile sig_atomic_t stop_signal = 0;

void exit_handler(int signum)
{
	if (signum == SIGQUIT || signum == SIGTERM)
	{
		stop_signal = 1;
	}
}


int main(int argc, char **argv)
{
	char *ready_fd = getenv("EXTRAE_UNCORE_READY_FD");

	debug_msg(stderr, "[DEBUG] UNCORE SERVICE INITIATES\n");

	signal(SIGQUIT, exit_handler);
	signal(SIGTERM, exit_handler);

	/* Started by the MPI tracing library, tell it when tracing */
	if (ready_fd != NULL)
	{
		int fd = atoi(ready_fd);

#if defined(__linux__)
		/* Do not inherit the binding of the rank that started it */
		cpu_set_t all_cpus;
		int cpu;
		CPU_ZERO(&all_cpus);
		for (cpu = 0; cpu < CPU_SETSIZE; cpu++)
			CPU_SET(cpu, &all_cpus);
		sched_setaffinity(0, sizeof(all_cpus), &all_cpus);
#endif

		/* The tracing library is preloaded */
		int (*is_initialized)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, "Extrae_is_initialized");

		if (is_initialized != NULL && is_initialized() != 0)
		{
			if (write(fd, "1", 1) != 1)
			{
				debug_msg(stderr, "[DEBUG] UNCORE SERVICE CANNOT NOTIFY ITS PARENT\n");
			}
		}
		close(fd);
	}

	while(!stop_signal) sleep(1);

	debug_msg(stderr, "[DEBUG] UNCORE READER QUITS\n");

	return 0;
}
