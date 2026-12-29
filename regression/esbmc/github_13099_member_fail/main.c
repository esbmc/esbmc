/* Pointers held in a struct that symex splits into its fields (#13099). */
int nondet_int(void);

struct pair
{
  int *p;
  int *r;
};

int main(void)
{
  int x = 1;
  struct pair s;
  s.p = nondet_int() ? &x : 0;
  s.r = nondet_int() ? &x : 0;
  if (!s.p)
    return 0;
  return *s.p + *s.r;
}
