// --show-goto-value-sets crashed when a called function began with a bounds
// check: the check carried no function name, so the call edge looked up none.
int tab[2];
int x;

int get(int *q, int i)
{
  return tab[i] + *q;
}

int main()
{
  return get(&x, 1);
}
