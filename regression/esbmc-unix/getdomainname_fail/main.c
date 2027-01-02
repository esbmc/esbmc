#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>

int main(void)
{
  char name[8] = "";
  if (getdomainname(name, sizeof(name)) == 0)
    assert(name[0] == 0);
}
