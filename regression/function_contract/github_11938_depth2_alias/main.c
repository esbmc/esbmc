struct node
{
  int v;
  struct node *next;
};

void bump(struct node *n)
{
  __ESBMC_requires(__ESBMC_is_fresh(n, sizeof(struct node)));
  __ESBMC_assigns(n->v);
  n->v = n->v + 1;
}

int main(void)
{
  struct node a = {0, 0};
  a.next = &a;
  bump(&a);
  return 0;
}
