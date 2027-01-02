#include <assert.h>
#include <search.h>
#include <stddef.h>

int compare(const void *a, const void *b)
{
  return *(const int *)a - *(const int *)b;
}

int visited[8], count;

void visit(const void *node, VISIT when, int level)
{
  if (when == postorder || when == leaf)
    visited[count++] = **(int *const *)node;
}

int main(void)
{
  int values[] = {4, 2, 6, 5}, same = 2, other = 3;
  void *root = NULL;
  for (int i = 0; i < 4; i++)
    assert(*(int **)tsearch(&values[i], &root, compare) == &values[i]);
  assert(*(int **)tsearch(&same, &root, compare) == &values[1]);
  assert(tfind(&other, &root, compare) == NULL);

  twalk(root, visit);
  assert(count == 4);
  assert(visited[0] == 2 && visited[1] == 4);
  assert(visited[2] == 5 && visited[3] == 6);

  assert(tdelete(&other, &root, compare) == NULL);
  for (int i = 0; i < 4; i++)
    assert(tdelete(&values[i], &root, compare) != NULL);
  assert(root == NULL);
  return 0;
}
