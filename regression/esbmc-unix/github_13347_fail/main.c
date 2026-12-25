#include <assert.h>
#include <unistd.h>

/* getopt() consumes argv[1], so optind becomes 2. */
int main(void)
{
  char *argv[] = {"prog", "-a", 0};
  optind = 1;
  getopt(2, argv, "a");
  assert(optind == 1);
  return 0;
}
