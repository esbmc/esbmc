#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>

int shared;

void *add(void *arg)
{
  sem_t *lock = arg;
  sem_wait(lock);
  int old = shared;
  shared = old + 1;
  sem_post(lock);
  return 0;
}

int main(void)
{
  sem_t *lock = sem_open("/a", O_CREAT, 0600, 1);
  if (lock == SEM_FAILED)
    return 1;
  pthread_t thread;
  pthread_create(&thread, 0, add, lock);
  add(lock);
  pthread_join(thread, 0);
  assert(shared == 2);
  sem_close(lock);
  sem_unlink("/a");
  return 0;
}
