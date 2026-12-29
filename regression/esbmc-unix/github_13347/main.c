#include <assert.h>
#include <unistd.h>

/* optind is 1 before the first call, never passes argc, and does not move back
 * while getopt() is still returning options. */
int main(void)
{
  char *argv[] = {"prog", "-a", "x", 0};
  assert(optind == 1);
  getopt(3, argv, "a");
  int first = optind;
  assert(first >= 1 && first <= 3);
  int c = getopt(3, argv, "a");
  assert(c == -1 || optind >= first);
  assert(optind >= 1 && optind <= 3);
  optind = 0; /* glibc: restart the scan */
  getopt(3, argv, "a");
  assert(optind >= 1 && optind <= 3);
  return 0;
}
