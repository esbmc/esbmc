#include <assert.h>
#include <getopt.h>
#include <stddef.h>

/* #13743: a match stores the position of its table entry in *longindex. */
int main(void)
{
  struct option options[] = {{"one", 0, NULL, 1}, {"two", 0, NULL, 2}, {0}};
  char *arguments[] = {"program", "--two", NULL};
  int index = 9;
  getopt_long_only(2, arguments, "", options, &index);
  assert(index == 9);
  return 0;
}
