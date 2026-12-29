#include <pthread.h>
struct S { int a, b; } s1, s2;
int c = 1;
void *t(void *p) { s1.a = 1; return 0; }
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  int v = (c ? s1 : s2).a;
  return v;
}
