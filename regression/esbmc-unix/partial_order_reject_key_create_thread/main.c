/* #10990: the model's key count is renamed in symex's thread order. */
#include <pthread.h>
pthread_key_t key;
void *worker(void *arg)
{
  pthread_key_create(&key, 0);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  return 0;
}
