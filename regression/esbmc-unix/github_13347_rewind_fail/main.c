#include <assert.h>
#include <unistd.h>

/* The first call skips "file1" and leaves optind at 3; the second ends the scan
 * and glibc moves optind back to 2, the first operand after permutation. */
int main(void)
{
  char *argv[] = {"prog", "file1", "-a", "file2", 0};
  getopt(4, argv, "a");
  int first = optind;
  getopt(4, argv, "a");
  assert(optind >= first);
  return 0;
}
