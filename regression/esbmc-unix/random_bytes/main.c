#include <assert.h>
#include <sys/types.h>
#include <sys/random.h>

ssize_t getrandom(void *buf, size_t size, unsigned int flags);
unsigned int arc4random_uniform(unsigned int bound);

int main()
{
  unsigned char bytes[300];
  assert(getentropy(bytes, sizeof(bytes)) == -1);
  int result = getentropy(bytes, 16);
  assert(result == 0 || result == -1);
  ssize_t count = getrandom(bytes, sizeof(bytes), 0);
  assert(count == -1 || (count > 0 && count <= 300));
  assert(arc4random_uniform(6) < 6 && arc4random_uniform(0) == 0);
}
