/* #10990: main reads s.flag and then s.data; if it sees t1's flag, it also
 * sees t1's data. */
#include <pthread.h>
#include <assert.h>
struct msg
{
  int data;
  int pad[2];
  int flag;
} s;
void *t1(void *arg)
{
  s.data = 42;
  s.flag = 1;
  return 0;
}
void *t2(void *arg)
{
  s.pad[1] = 7;
  return 0;
}
int main()
{
  pthread_t x, y;
  pthread_create(&x, 0, t1, 0);
  pthread_create(&y, 0, t2, 0);
  int f = s.flag;
  int d = s.data;
  assert(f == 0 || d == 42);
  return 0;
}
