// #11409: under --partial-order, argv[0] is a valid pointer, not NULL.
#include <assert.h>

int main(int argc, char **argv)
{
  assert(argv[0] == 0);
  return 0;
}
