// #11409: under --partial-order, argv[argc] is NULL (C11 5.1.2.2.1p2).
#include <assert.h>

int main(int argc, char **argv)
{
  assert(argc >= 1 ? argv[argc] == 0 : 1);
  return 0;
}
