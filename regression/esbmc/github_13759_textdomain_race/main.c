#include <assert.h>
#include <pthread.h>

char *textdomain(const char *domainname);

void *set_one(void *arg)
{
  textdomain("one");
  return 0;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, 0, set_one, 0);
  char *set = textdomain("two");
  pthread_join(thread, 0);
  if (set)
    assert(textdomain(0)[0] != 'm');
}
