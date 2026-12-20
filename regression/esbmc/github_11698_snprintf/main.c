/* GitHub #11698 */
#include <assert.h>
#include <stdio.h>
int main(void)
{
  char f[1] = "";
  char d[3] = "ab";
  snprintf(d, sizeof d, f);
  assert(d[0] != '\0');
}
