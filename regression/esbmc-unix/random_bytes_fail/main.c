#include <assert.h>
#include <sys/types.h>
#include <sys/random.h>

int main()
{
  unsigned char key[16] = {0};
  if (!getentropy(key, sizeof(key)))
    assert(key[3] == 0);
}
