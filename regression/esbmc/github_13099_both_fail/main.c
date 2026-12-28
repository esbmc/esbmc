/* Two violations on one line are two failed rows, also where one pointer is
 * read through the other (#13099). */
int nondet_int(void);

struct node
{
  int a;
  struct node *n;
};

int main(void)
{
  struct node x = {1, 0};
  struct node *p = nondet_int() ? &x : 0;
  int *r = nondet_int() ? &x.a : 0;
  if (nondet_int())
    return p->n->a;
  return x.a + *r + *(int *)p;
}
