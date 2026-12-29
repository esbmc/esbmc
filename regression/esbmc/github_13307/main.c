#include <assert.h>
#include <stdlib.h>
struct user
{
  int id;
  int link;
};
struct bucket
{
  int *head;
  unsigned count;
} b[32];
struct bucket *table = b;

int main(void)
{
  struct user *u = malloc(sizeof *u);
  if (!u)
    exit(1);
  u->id = 3;
  u->link = 7;
  struct bucket *h = &table[1];
  h->head = &u->link;
  while (h->count < 5)
    h->count++;
  assert(h->count == 5);
  return 0;
}
