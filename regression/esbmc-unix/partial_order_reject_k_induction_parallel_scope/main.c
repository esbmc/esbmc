/* #10990: each parallel k-induction process runs the --partial-order scope
 * check on the program it builds. */
#include <pthread.h>
int x;
pthread_key_t k;
void *t(void *arg)
{
  pthread_key_create(&k, 0);
  x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  return 0;
}
