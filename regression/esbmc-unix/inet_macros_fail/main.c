#include <assert.h>
#include <sys/wait.h>
#include <arpa/inet.h>

int main(void)
{
  unsigned short s = htons(0x0102);
  assert(((unsigned char *)&s)[0] == 2);
}
