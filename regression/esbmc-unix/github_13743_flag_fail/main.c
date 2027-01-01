#include <assert.h>
#include <getopt.h>
#include <stddef.h>

int verbose = 0;

/* #13743: a match stores val through a non-null flag and returns 0. */
int main(void)
{
  struct option options[] = {{"verbose", no_argument, &verbose, 1}, {0}};
  char *arguments[] = {"program", "--verbose", NULL};
  getopt_long(2, arguments, "", options, NULL);
  assert(verbose == 0);
  return 0;
}
