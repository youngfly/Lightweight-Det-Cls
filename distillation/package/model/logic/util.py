#encoding=utf-8
import os
import xml.etree.cElementTree as ET
import xml.dom.minidom

def get_file_names(folder=None, file_ext=None):
    """ Get the related path of all files with the given file extension in given folder
    :param folder:
    :param file_ext:
    :return:
    """
    file_list = []
    if folder is None:
        return file_list
    file_names = os.listdir(folder)
    for file_name in file_names:
        if file_ext is None:
            file_list.append(file_name)
            continue
        if file_name.endswith(file_ext):
            file_list.append(file_name)
    return file_list


def parse_input_xml(xml_path):
    """ 解析输入的xml文件，获取task相关信息
    :param xml_path: xml路径
    :return: input_path, output_path
    """
    tree = ET.ElementTree(file=xml_path)
    root = tree.getroot()
    input_img_node = root.find("InputImage")
    input_path = input_img_node.text#.encode(encoding='utf-8')
    input_img_node = root.find("OutputXml")
    output_path = input_img_node.text#.encode(encoding='utf-8')
    
    return input_path, output_path



def obj_to_det_xml(obj_list, xml_path,
                   satellite_name='', sensor_name='', imaging_time='',
                   resolution=0, target_name='', target_id=''):
    """ 将结果存储到指定xml
    :param obj_list: 检测识别结果
    :param xml_path: xml存储路径
    :return: 无
    """
    obj_n = len(obj_list)
    doc = xml.dom.minidom.Document()
    root_node = doc.createElement("ImageInfo")
    root_node.setAttribute("satellite", satellite_name)
    root_node.setAttribute("sensor", sensor_name)
    root_node.setAttribute("imagingtime", imaging_time)
    root_node.setAttribute("resolution", "%.2f" % float(resolution))
    doc.appendChild(root_node)

    BaseInfo_node = doc.createElement("BaseInfo")
    BaseInfo_node.setAttribute("name", target_name)
    BaseInfo_node.setAttribute("ID", target_id)
    BaseInfo_node.setAttribute("description", "target detection result")
    root_node.appendChild(BaseInfo_node)

    result_node = doc.createElement("result")
    DetectNumber_node = doc.createElement("DetectNumber")
    DetectNumber_value = doc.createTextNode(str(obj_n))
    DetectNumber_node.appendChild(DetectNumber_value)
    result_node.appendChild(DetectNumber_node)

    for ii in range(obj_n):
        obj = obj_list[ii]
        DetectResult_node = doc.createElement("DetectResult")

        PossibleResults = doc.createElement("PossibleResults")
        Type_node = doc.createElement("Type")
        typename = doc.createTextNode(obj.name)
        Type_node.appendChild(typename)
        PossibleResults.appendChild(Type_node)
        
        Reliability = doc.createElement("Reliability")
        score = doc.createTextNode("%.3f" % obj.prob)
        Reliability.appendChild(score)
        PossibleResults.appendChild(Reliability)

        ResultID_node = doc.createElement("ResultID")
        ResultID_value = doc.createTextNode(str(ii))
        ResultID_node.appendChild(ResultID_value)

        Shape_node = doc.createElement("Shape")
        for pt in obj.im_pts:
            Point_node = doc.createElement("Point")
            Point_value = doc.createTextNode("%.6f, %.6f" % (pt.x, pt.y))
            Point_node.appendChild(Point_value)
            Shape_node.appendChild(Point_node)

        Location_node = doc.createElement("Location")
        Location_value = doc.createTextNode("unknown")
        Location_node.appendChild(Location_value)

        CenterLonLat_node = doc.createElement("CenterLonLat")
        CenterLonLat_value = doc.createTextNode("0.000000, 0.000000")
        CenterLonLat_node.appendChild(CenterLonLat_value)

        Length_node = doc.createElement("Length")
        Length_value = doc.createTextNode("0")
        Length_node.appendChild(Length_value)

        Width_node = doc.createElement("Width")
        Width_value = doc.createTextNode("0")
        Width_node.appendChild(Width_value)

        Area_node = doc.createElement("Area")
        Area_value = doc.createTextNode("0")
        Area_node.appendChild(Area_value)

        Angle_node = doc.createElement("Angle")
        Angle_value = doc.createTextNode("0")
        Angle_node.appendChild(Angle_value)

        Probability_node = doc.createElement("Probability")
        Probability_value = doc.createTextNode("1.0")
        Probability_node.appendChild(Probability_value)

        ResultImagePath_node = doc.createElement("ResultImagePath")
        ResultImagePath_value = doc.createTextNode(" ")
        ResultImagePath_node.appendChild(ResultImagePath_value)

        ValidationName_node = doc.createElement("ValidationName")
        ValidationName_value = doc.createTextNode(" ")
        ValidationName_node.appendChild(ValidationName_value)


        for weapon in obj.weapons:
            PossibleResults_node = doc.createElement("PossibleResults")

            Type_node = doc.createElement("Type")
            Type_value = doc.createTextNode("%s" % weapon.name)
            Type_node.appendChild(Type_value)

            Reliability_node = doc.createElement("Reliability")
            Reliability_value = doc.createTextNode("%.3f" % weapon.prob)
            Reliability_node.appendChild(Reliability_value)

            PossibleResults_node.appendChild(Type_node)
            PossibleResults_node.appendChild(Reliability_node)
            DetectResult_node.appendChild(PossibleResults_node)

        DetectResult_node.appendChild(PossibleResults)
        DetectResult_node.appendChild(ResultID_node)
        DetectResult_node.appendChild(Shape_node)
        DetectResult_node.appendChild(Location_node)
        DetectResult_node.appendChild(CenterLonLat_node)
        DetectResult_node.appendChild(Length_node)
        DetectResult_node.appendChild(Width_node)
        DetectResult_node.appendChild(Area_node)
        DetectResult_node.appendChild(Angle_node)
        DetectResult_node.appendChild(Probability_node)
        DetectResult_node.appendChild(ResultImagePath_node)
        DetectResult_node.appendChild(ValidationName_node)

        result_node.appendChild(DetectResult_node)
    root_node.appendChild(result_node)

    with open(xml_path, "wb+") as f:
        f.write(doc.toprettyxml(indent="\t", newl="\n", encoding="utf-8"))

