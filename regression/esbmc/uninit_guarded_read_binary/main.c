// main.goto: goto-cc 6.11.0 -o main.goto main.c
int nondet_int(void);

int main(void)
{
  int set = nondet_int();
  int x;
  if (set)
    x = 1;
  __CPROVER_assert(set ==> x == 1, "implied");
  return 0;
}
