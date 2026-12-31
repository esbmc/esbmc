#include <assert.h>
#include <unistd.h>

/* #13743: "-ofile" makes optarg point at "file", inside the argv element. */
int main(void)
{
  char *arguments[] = {"program", "-ofile", NULL};
  if (getopt(2, arguments, "o:") == 'o')
    assert(optarg[0] != 'f');
  return 0;
}
