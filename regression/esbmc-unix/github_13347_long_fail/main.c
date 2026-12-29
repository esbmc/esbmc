#include <assert.h>
#include <getopt.h>

/* getopt_long() consumes argv[1], so optind becomes 2. */
int main(void)
{
  char *argv[] = {"prog", "--all", 0};
  struct option longopts[] = {{"all", no_argument, 0, 'a'}, {0, 0, 0, 0}};
  optind = 1;
  getopt_long(2, argv, "a", longopts, 0);
  assert(optind == 1);
  return 0;
}
