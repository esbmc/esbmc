#include <assert.h>
#include <stdlib.h>
#include <unistd.h>
int main(void)
{
  char name[] = "aXXXXXX";
  if (mkstemp(name) != -1)
    assert(name[1] == 'X');
}
