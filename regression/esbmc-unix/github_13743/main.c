#include <assert.h>
#include <getopt.h>
#include <stddef.h>
#include <string.h>

/* #13743: a match writes flag and longindex from one entry before the null
 * name, and 0 is returned only for such a match.  Neither the uninitialized
 * entries after the null name nor the bytes after the argument are read. */
int main(void)
{
  int verbose = 0, index = 9;
  struct option options[5];
  options[0] = (struct option){"verbose", no_argument, &verbose, 5};
  options[1] = (struct option){"two", no_argument, NULL, 2};
  options[2] = (struct option){0};
  struct
  {
    char text[8];
    int number;
  } argument = {"-ab", 3};
  char *arguments[] = {"program", argument.text, NULL};
  int c = getopt_long(2, arguments, "ab:", options, &index);
  assert(index == 0 || index == 1 || index == 9);
  assert(verbose == (index == 0 ? 5 : 0));
  if (c == 0)
    assert(options[index].flag == &verbose);
  if (index == 1)
    assert(c == 2);
  if (c == 'b')
    assert(strlen(optarg) <= 7);
  return 0;
}
