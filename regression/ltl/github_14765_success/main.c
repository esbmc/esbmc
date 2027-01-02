unsigned nondet_uint(void);

int main(void)
{
  unsigned x = nondet_uint();
  return x == 4242u;
}
