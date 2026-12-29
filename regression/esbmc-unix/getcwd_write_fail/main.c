#include <assert.h>
#include <unistd.h>

int main(void)
{
  char a[4] = "";
  if (getcwd(a, sizeof a))
    // the call writes the name
    assert(a[0] == 0);
}
