/* The clause names a member of the third node. The body writes the second. */
typedef struct Node { int val; struct Node *next; } Node;

void write_third(Node *n, int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(n, sizeof(Node)));
  __ESBMC_requires(__ESBMC_is_fresh(n->next, sizeof(Node)));
  __ESBMC_requires(__ESBMC_is_fresh(n->next->next, sizeof(Node)));
  __ESBMC_assigns(n->next->next->val);
  __ESBMC_ensures(1);
  n->next->val = v;
}

int main()
{
  return 0;
}
