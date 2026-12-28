#include <pthread.h>
void *worker(void *arg)
{
  char **v = arg;
  v[0] = 0;
  return 0;
}
/* argv has a value before the assignment. */
int main(int argc, char **argv)
{
  if (argc > 100)
    argv = 0;
  pthread_t t;
  pthread_create(&t, 0, worker, argv);
  argv[0] = 0;
  return 0;
}
