#include <assert.h>

int main(int argc, char **argv)
{
  assert(argc >= 1 ? argv[argc] == 0 : 1);
  assert(argc < 3);
  return 0;
}
