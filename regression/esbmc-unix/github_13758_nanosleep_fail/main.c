#include <assert.h>
#include <time.h>

int main(void)
{
  struct timespec time = {0, 1000};
  assert(nanosleep(&time, NULL) == 0);
}
