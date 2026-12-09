# DeepSpeed Project Charter and Governance

This charter sets forth the responsibilities and procedures for technical contribution to, and oversight of, the DeepSpeed open source project (the "Project"). The Project is a Technical Project hosted by the PyTorch Foundation, a directed fund of The Linux Foundation (the "PyTorch Foundation"), and operates as a series of LF Projects, LLC ("LF Projects"). All contributors (including committers, maintainers, and other technical positions) and other participants in the Project (collectively, "Collaborators") must comply with the terms of this Charter.

Technical oversight of the Project rests with the Project's Technical Steering Committee as described below. Consistent with the PyTorch Foundation Charter, the PyTorch Foundation's Governing Board does not establish or modify the Project's technical governance, contribution guidelines, or licenses.

## 1. Mission and Scope of the Project

The mission of the Project is to provide a deep learning optimization library that makes distributed training and inference easy, efficient, and effective.

The scope of the Project includes collaborative development under the Project License (as defined herein) supporting the mission, including documentation, testing, integration, and the creation of other artifacts that aid the development, deployment, operation, or adoption of the open source project.

## 2. Technical Steering Committee

1. The Technical Steering Committee (the "TSC") will be responsible for all technical oversight of the open source Project.

2. The TSC voting members are initially the Project's Committers. The current Committers of the Project are listed in the `COMMITTERS.md` file within the Project's code repository. The TSC may choose an alternative approach for determining the voting members of the TSC, and any such alternative approach will be documented in the Project's code repository (in `COMMITTERS.md` or `CONTRIBUTING.md`).

    Meetings of the TSC are limited to TSC members and guests invited by the TSC, and can be conducted electronically, via teleconference, or in person. Invited guests may participate in discussion but may not vote. Consistent with Section 4.5, the outcomes of TSC meetings, including decisions, proposals, and status, will be made publicly available.

3. TSC projects generally will involve Contributors and Committers. The TSC may adopt or modify roles so long as the roles are documented in the Project's code repository (in `COMMITTERS.md` or `CONTRIBUTING.md`). Unless otherwise documented:

    - **Contributors** include anyone in the technical community that contributes code, documentation, or other technical artifacts to the Project.
    - **Committers** are Contributors who have earned the ability to modify ("commit") source code, documentation, or other technical artifacts in a project's repository.
    - A Contributor may become a Committer by a majority approval of the existing Committers. A Committer may be removed by a majority approval of the other existing Committers.

4. Participation in the Project through becoming a Contributor and Committer is open to anyone so long as they abide by the terms of this Charter.

5. The TSC may:

    - Establish workflow procedures for the submission, approval, and closure/archiving of projects.
    - Set requirements for the promotion of Contributors to Committer status, as applicable.
    - Amend, adjust, refine and/or eliminate the roles of Contributors and Committers, and create new roles, and publicly document any TSC roles, as it sees fit.

6. The TSC may elect a TSC Chair, who will preside over meetings of the TSC and will serve until their resignation or replacement by the TSC. The TSC Chair, or any other TSC member so designated by the TSC, will serve as the primary communication contact between the Project and the PyTorch Foundation and The Linux Foundation.

7. While the Project is a TAC Project (as defined in the PyTorch Foundation Charter), the TSC will appoint one representative to the PyTorch Foundation's Technical Advisory Council (the "TAC"). The TSC may designate the TSC Chair or any other individual as its TAC representative, and may replace that representative at any time. The TAC representative will keep the TSC informed of TAC activities, represent the Project's technical interests to the TAC, and relay TAC recommendations, project lifecycle procedures, and other TAC matters to the TSC.

8. Responsibilities: The TSC will be responsible for all aspects of oversight relating to the Project, which may include:

    - Coordinating the technical direction of the Project.
    - Approving project or system proposals (including, but not limited to, incubation, deprecation, and changes to a sub-project's scope).
    - Organizing sub-projects and removing sub-projects.
    - Creating sub-committees or working groups to focus on cross-project technical issues and requirements.
    - Appointing representatives to work with other open source or open standards communities, including the TAC and other Technical Projects of the PyTorch Foundation.
    - Establishing community norms, workflows, issuing releases, and security issue reporting policies.
    - Approving and implementing policies and processes for contributing (to be published in the `CONTRIBUTING.md` file), and resolving matters or concerns that arise under them as set forth in Section 3 of this Charter.
    - Participating in, and complying with, project lifecycle procedures and processes adopted by the TAC and the PyTorch Foundation's Governing Board that apply to the Project.
    - Discussions, seeking consensus, and where necessary, voting on technical matters relating to the code base that affect multiple projects.
    - Coordinating any marketing, events, or communications regarding the Project, in coordination with The Linux Foundation and the PyTorch Foundation where required by the PyTorch Foundation Charter.

## 3. TSC Voting

1. While the Project aims to operate as a consensus-based community, if any TSC decision requires a vote to move the Project forward, the voting members of the TSC will vote on a one vote per voting member basis.

2. Quorum for TSC meetings requires at least fifty percent of all voting members of the TSC to be present. The TSC may continue to meet if quorum is not met but will be prevented from making any decisions at the meeting.

3. Except as provided in Sections 7.3 and 8.1, decisions by vote at a meeting require a majority vote of those in attendance, provided quorum is met. Decisions made by electronic vote without a meeting require a majority vote of all voting members of the TSC.

4. A vote that the TSC cannot resolve does not carry, and the status quo continues.

## 4. Compliance with Policies

1. This Charter is subject to the governing documents of LF Projects that apply to the Project and to the PyTorch Foundation Charter, each as amended from time to time. Collaborators will comply with the policies of LF Projects as may be adopted and amended by LF Projects, including, without limitation, the policies listed at https://lfprojects.org/policies/, and with the policies of the PyTorch Foundation that apply to Technical Projects.

2. All Collaborators must abide by the PyTorch Foundation Code of Conduct (https://pytorch.org/code-of-conduct/), which the Project has adopted. The TSC may adopt supplemental conduct guidance for the Project that is consistent with the PyTorch Foundation Code of Conduct.

3. When amending or adopting any policy applicable to the Project, LF Projects will publish such policy, as to be amended or adopted, on its website at least 30 days prior to such policy taking effect; provided, however, that in the case of any amendment of the Trademark Policy or Terms of Use of LF Projects, any such amendment is effective upon publication on the LF Projects website.

4. All Collaborators must allow open participation from any individual or organization meeting the requirements for contributing under this Charter and any policies adopted for all Collaborators by the TSC, regardless of competitive interests. Put another way, the Project community must not seek to exclude any participant based on any criteria, requirement, or reason other than those that are reasonable and applied on a non-discriminatory basis to all Collaborators in the Project community.

5. The Project will operate in a transparent, open, collaborative, and ethical manner at all times. The output of all Project discussions, proposals, timelines, decisions, and status should be made open and easily visible to all. Any potential violations of this requirement should be reported immediately to the TSC.

6. Technical governance of the Project, including contribution guidelines, the roles and status levels of Collaborators, and the licenses for Project code, is established by this Charter and the TSC. Consistent with the PyTorch Foundation Charter, the PyTorch Foundation's Governing Board is not responsible for or involved in these matters.

## 5. Community Assets

1. LF Projects (or The Linux Foundation, as provided in the PyTorch Foundation Charter) will hold title to all trade or service marks used by the Project ("Project Trademarks"), whether based on common law or registered rights. Project Trademarks will be transferred and assigned to LF Projects to hold on behalf of the Project. Any use of any Project Trademarks by Collaborators in the Project will be in accordance with the license from LF Projects and inure to the benefit of LF Projects.

2. The Project will, as permitted and in accordance with such license from LF Projects, develop and own all Project GitHub and social media accounts, and domain name registrations created by the Project community.

3. Under no circumstances will LF Projects or The Linux Foundation be expected or required to undertake any action on behalf of the Project that is inconsistent with the tax-exempt status or purpose, as applicable, of The Linux Foundation or LF Projects.

## 6. General Rules and Operations

The Project will:

1. Engage in the work of the Project in a professional manner consistent with maintaining a cohesive community, while also maintaining the goodwill and esteem of LF Projects, The Linux Foundation, the PyTorch Foundation, and other partner organizations in the open source community.
2. Respect the rights of all trademark owners, including any branding and trademark usage guidelines.

## 7. Intellectual Property Policy

1. Collaborators acknowledge that the copyright in all new contributions will be retained by the copyright holder as independent works of authorship and that no contributor or copyright holder will be required to assign copyrights to the Project.

2. Except as described in Section 7.3, all contributions to the Project are subject to the following:

    - All new inbound code contributions to the Project must be made using Apache License, Version 2.0 available at http://www.apache.org/licenses/LICENSE-2.0 (the "Project License").
    - All new inbound code contributions must also be accompanied by a Developer Certificate of Origin (http://developercertificate.org) sign-off in the source code system that is submitted through a TSC-approved contribution process which will bind the authorized contributor and, if not self-employed, their employer to the applicable license.
    - All outbound code will be made available under the Project License.
    - Documentation will be received and made available by the Project under the Creative Commons Attribution 4.0 International License (available at http://creativecommons.org/licenses/by/4.0/).
    - The Project may seek to integrate and contribute back to other open source projects ("Upstream Projects"). In such cases, the Project will conform to all license requirements of the Upstream Projects, including dependencies, leveraged by the Project. Upstream Project code contributions not stored within the Project's main code repository will comply with the contribution process and license terms for the applicable Upstream Project.

3. The TSC may approve the use of an alternative license or licenses for inbound or outbound contributions on an exception basis. To request an exception, please describe the contribution, the alternative open source license(s), and the justification for using an alternative open source license for the Project. License exceptions must be approved by a two-thirds vote of the entire TSC.

4. Contributed files should contain license information, such as SPDX short form identifiers, indicating the open source license or licenses pertaining to the file.

## 8. Amendments

1. This charter may be amended by a two-thirds vote of the entire TSC and is subject to approval by LF Projects.
