#include <assert.h>
#include <getopt.h>
#include <string.h>

/* #13743: "--out=file" makes optarg point at "file". */
int main(void)
{
  struct option options[] = {{"out", required_argument, NULL, 'o'}, {0}};
  char *arguments[] = {"program", "--out=file", NULL};
  if (getopt_long(2, arguments, "", options, NULL) == 'o')
    assert(strcmp(optarg, "file") != 0);
  return 0;
}
