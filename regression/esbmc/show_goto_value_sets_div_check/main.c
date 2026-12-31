// As show_goto_value_sets_bounds_check, with a division-by-zero check first in
// the called function.
int x;

int quot(int *q, int d)
{
  return 10 / d + *q;
}

int main()
{
  return quot(&x, 2);
}
