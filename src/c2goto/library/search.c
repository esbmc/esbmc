#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <search.h>
#  include <stddef.h>
#  include <stdlib.h>
#  include <string.h>

void *lfind(
  const void *key,
  const void *base,
  size_t *count,
  size_t size,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  const char *element = base;
  for (size_t i = 0; i < *count; i++, element += size)
    if (compare(key, element) == 0)
      return (void *)element;
  return NULL;
}

/* Appends KEY when no element equals it. */
void *lsearch(
  const void *key,
  void *base,
  size_t *count,
  size_t size,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  void *found = lfind(key, base, count, size, compare);
  if (found)
    return found;
  return memcpy((char *)base + (*count)++ * size, key, size);
}

/* An element of a doubly linked list starts with a pointer to the next element
   and one to the previous. */
void insque(void *element, void *previous)
{
__ESBMC_HIDE:;
  void **link = element, **before = previous;
  void **after = before ? before[0] : NULL;
  link[0] = after;
  link[1] = before;
  if (before)
    before[0] = link;
  if (after)
    after[1] = link;
}

void remque(void *element)
{
__ESBMC_HIDE:;
  void **link = element;
  void **after = link[0], **before = link[1];
  if (after)
    after[1] = before;
  if (before)
    before[0] = after;
}

/* A node of the tree of tsearch(): the element comes first, as POSIX asks. The
 * tree is not balanced, so only its order is that of a C library. */
struct __esbmc_node
{
  const void *key;
  struct __esbmc_node *left, *right;
};

/* The link to the node that equals KEY, or else to where it belongs. PARENT,
 * if not null, is set to the node that holds the link. */
static struct __esbmc_node **__esbmc_find_node(
  const void *key,
  void *const *root,
  int (*compare)(const void *, const void *),
  struct __esbmc_node **parent)
{
__ESBMC_HIDE:;
  struct __esbmc_node **link = (struct __esbmc_node **)root;
  while (*link)
  {
    int order = compare(key, (*link)->key);
    if (order == 0)
      break;
    if (parent)
      *parent = *link;
    link = order < 0 ? &(*link)->left : &(*link)->right;
  }
  return link;
}

void *tfind(
  const void *key,
  void *const *root,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  return root ? *__esbmc_find_node(key, root, compare, NULL) : NULL;
}

void *tsearch(
  const void *key,
  void **root,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  if (!root)
    return NULL;
  struct __esbmc_node **link = __esbmc_find_node(key, root, compare, NULL);
  if (!*link)
  {
    struct __esbmc_node *node = malloc(sizeof(struct __esbmc_node));
    if (!node)
      return NULL;
    node->key = key;
    node->left = node->right = NULL;
    *link = node;
  }
  return *link;
}

/* Returns the parent of the node, or any pointer but a null one for the root.
 */
void *tdelete(
  const void *__restrict key,
  void **__restrict root,
  int (*compare)(const void *, const void *))
{
__ESBMC_HIDE:;
  if (!root)
    return NULL;
  struct __esbmc_node *parent = (struct __esbmc_node *)root;
  struct __esbmc_node **link = __esbmc_find_node(key, root, compare, &parent);
  struct __esbmc_node *node = *link;
  if (!node)
    return NULL;
  if (node->left && node->right)
  {
    // The next element takes the place of this one.
    struct __esbmc_node **next = &node->right;
    while ((*next)->left)
      next = &(*next)->left;
    struct __esbmc_node *moved = *next;
    *next = moved->right;
    moved->left = node->left;
    moved->right = node->right;
    *link = moved;
  }
  else
    *link = node->left ? node->left : node->right;
  free(node);
  return parent;
}

static void __esbmc_walk(
  const struct __esbmc_node *node,
  void (*action)(const void *, VISIT, int),
  int level)
{
__ESBMC_HIDE:;
  if (!node->left && !node->right)
  {
    action(node, leaf, level);
    return;
  }
  action(node, preorder, level);
  if (node->left)
    __esbmc_walk(node->left, action, level + 1);
  action(node, postorder, level);
  if (node->right)
    __esbmc_walk(node->right, action, level + 1);
  action(node, endorder, level);
}

void twalk(const void *root, void (*action)(const void *, VISIT, int))
{
__ESBMC_HIDE:;
  if (root)
    __esbmc_walk(root, action, 0);
}
#endif
