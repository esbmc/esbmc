#include <assert.h>
#include <pthread.h>

extern int nondet_int(void);

static int ready;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *set_ready(void *arg)
{
  pthread_mutex_lock(&lock);
  ready = 1;
  pthread_mutex_unlock(&lock);
  return 0;
}

static void *check_ready(void *arg)
{
  pthread_mutex_lock(&lock);
  if (ready)
    assert(nondet_int() == 0);
  pthread_mutex_unlock(&lock);
  return 0;
}

int main(void)
{
  pthread_t setter, checker;
  pthread_create(&setter, 0, set_ready, 0);
  pthread_create(&checker, 0, check_ready, 0);
  pthread_join(setter, 0);
  pthread_join(checker, 0);
  return 0;
}
