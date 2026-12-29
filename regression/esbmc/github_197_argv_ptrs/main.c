// As github_197, with argv pointing at an array of string pointers rather
// than at a char[2][1] whose bytes are read back as pointers.
#include <stdio.h>
#include <string.h>

int main(int argc, char *argv[])
{
  const char *helpText = "usage: main [--ht]\n";
  int hyperthreading = 0;
  argc = 2;
  char *test[2] = {"c", "d"};
  argv = test;

  /* Parse arguments */
  for (int x = 1; x < argc; ++x)
  {
    if (argv[x][0] != '-')
      break;

    if (!strcmp(argv[x], "--help"))
    {
      fputs(helpText, stderr);
      return 1;
    }

    if (!strcmp(argv[x], "--ht"))
    {
      hyperthreading = 1;
      continue;
    }
  }

  return 0;
}
