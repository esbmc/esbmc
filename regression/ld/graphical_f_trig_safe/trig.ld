<?xml version="1.0" encoding="utf-8"?>
<!-- #7483: an F_TRIG on Btn drives Pulse; a falling contact on Btn drives Edge. -->
<project xmlns="http://www.plcopen.org/xml/tc6_0200">
  <fileHeader companyName="Anonymous" productName="Benchmark Suite" productVersion="1.0" creationDateTime="2026-12-18T00:00:00" />
  <contentHeader name="g_trig"><coordinateInfo><fbd><scaling x="1" y="1" /></fbd><ld><scaling x="1" y="1" /></ld><sfc><scaling x="1" y="1" /></sfc></coordinateInfo></contentHeader>
  <types><dataTypes /><pous><pou name="g_trig" pouType="program">
    <interface><inputVars><variable name="Btn"><type><BOOL /></type></variable></inputVars><outputVars><variable name="Pulse"><type><BOOL /></type></variable><variable name="Edge"><type><BOOL /></type></variable></outputVars></interface>
    <body><LD>
      <leftPowerRail localId="0"><position x="0" y="0" /><connectionPointOut formalParameter="none" /></leftPowerRail>
      <contact localId="3" negated="false" storage="none" edge="none"><position x="20" y="10" /><connectionPointIn><connection refLocalId="0" /></connectionPointIn><connectionPointOut /><variable>Btn</variable></contact>
      <block localId="5" width="60" height="40" typeName="F_TRIG" instanceName="F_TRIG0"><position x="60" y="10" /><inputVariables><variable formalParameter="CLK"><connectionPointIn><relPosition x="0" y="20" /><connection refLocalId="3" /></connectionPointIn></variable></inputVariables><inOutVariables /><outputVariables><variable formalParameter="Q"><connectionPointOut><relPosition x="60" y="20" /></connectionPointOut></variable></outputVariables></block>
      <coil localId="6" negated="false" storage="none"><position x="160" y="10" /><connectionPointIn><connection refLocalId="5" formalParameter="Q" /></connectionPointIn><connectionPointOut /><variable>Pulse</variable></coil>
      <contact localId="7" negated="false" storage="none" edge="falling"><position x="20" y="60" /><connectionPointIn><connection refLocalId="0" /></connectionPointIn><connectionPointOut /><variable>Btn</variable></contact>
      <coil localId="8" negated="false" storage="none"><position x="160" y="60" /><connectionPointIn><connection refLocalId="7" /></connectionPointIn><connectionPointOut /><variable>Edge</variable></coil>
      <rightPowerRail localId="2147483646"><position x="400" y="0" /><connectionPointIn><connection refLocalId="6" /><connection refLocalId="8" /></connectionPointIn></rightPowerRail>
    </LD></body>
  </pou></pous></types>
  <instances><configurations><configuration name="Config0"><resource name="Res0"><task name="tcyclic" interval="T#10ms" priority="0"><pouInstance name="inst0" typeName="g_trig" /></task></resource></configuration></configurations></instances>
</project>
