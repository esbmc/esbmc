/* A packed object may sit at any address, so the access may be misaligned. */
struct __attribute__((packed)) s
{
  char c[8];
};
int main(void)
{
  struct s x = {{0}};
  _Complex float *p = (_Complex float *)&x;
  _Complex float z = *p;
  return __imag__ z == 0;
}
