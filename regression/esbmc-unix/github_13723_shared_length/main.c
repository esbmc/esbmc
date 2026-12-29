#include <pthread.h>
#include <stddef.h>

struct request
{
  size_t length;
};

struct request request = {2};
struct request *current = &request;
char buffer[4];

void *writer(void *arg)
{
  (void)arg;
  buffer[3] = 1;
  return NULL;
}

int main(void)
{
  char data[2] = {0, 0};
  pthread_t t;
  pthread_create(&t, NULL, writer, NULL);
  __ESBMC_memcpy(buffer, data, current->length); // bytes 0 and 1 only
  pthread_join(t, NULL);
  return 0;
}
