// The kept iteration carries the underflow check, and this body stays in range.
#define N 100
int a[N];
int main(void)
{
  for (int i = 0; i < N; i++)
    a[i] = -100 - i;
  return 0;
}
