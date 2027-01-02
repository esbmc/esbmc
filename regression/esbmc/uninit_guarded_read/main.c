int nondet_int(void);

int main(void)
{
  int set = nondet_int();
  int x;
  int a[2];
  if (set)
  {
    x = 1;
    a[1] = 1;
  }

  int both = set && x;
  int either = !set || x;
  int chosen = set ? x : 0;
  int rejected = !set ? 0 : x;
  if (set && a[1] == 1)
    return both + either + chosen + rejected;
  return 0;
}
